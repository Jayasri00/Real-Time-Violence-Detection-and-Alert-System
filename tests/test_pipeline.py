"""Lightweight automated tests for the Violence Detection & Alert System.

Runs quickly with zero GPU or Twilio charges needed.
Run with:
    python -m pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings, load_settings
from core.model_loader import LoadedModel
from core.predictor import ViolencePredictor, preprocess_clip, sample_forward_frames
from core.stats_tracker import StatsTracker
from core.video_processor import ClipPrediction, extract_incident_segments
from services.alert_service import AlertService
from services.history_logger import HistoryLogger


def test_settings_detects_local_model() -> None:
    settings = load_settings()
    assert settings.num_frames == 16
    assert settings.image_size == 224
    assert settings.has_local_model is True, "Expected local fine-tuned RWF-2000 model in data/models/videomae/"
    assert settings.eval_plot_path.exists(), "Expected evaluation_results.png to exist"
    assert (settings.assets_dir / "evaluation_results.png").exists(), "Expected repo-tracked assets copy"


def test_sample_forward_frames_never_reverses_time() -> None:
    # Encode frame index in pixel value [0..7]
    frames = [np.full((10, 10, 3), i, dtype=np.uint8) for i in range(8)]
    sampled = sample_forward_frames(frames, target_count=16)
    values = [int(f[0, 0, 0]) for f in sampled]

    assert len(sampled) == 16
    assert values == sorted(values), f"Expected non-decreasing chronological order, got {values}"
    assert values[0] == 0 and values[-1] == 7


def test_preprocess_clip_matches_videomae_shape_and_dtype() -> None:
    frames = [np.full((120, 160, 3), 127, dtype=np.uint8) for _ in range(10)]
    tensor = preprocess_clip(frames, num_frames=16, image_size=224)

    assert tensor.shape == (1, 16, 3, 224, 224)
    assert tensor.dtype == np.float32
    # Near mid-gray after ImageNet normalization values should stay close to [-0.5, 0.5]
    assert -1.0 < float(tensor.mean()) < 1.0


def test_extract_incident_segments_groups_adjacent_clips() -> None:
    def _clip(idx: int, start: float, end: float, score: float) -> ClipPrediction:
        return ClipPrediction(
            clip_index=idx,
            start_seconds=start,
            end_seconds=end,
            frame_index=idx * 30,
            raw_violence_score=score,
            smoothed_violence_score=score,
            label="Violence" if score >= 0.75 else "Non-Violence",
            confidence=score if score >= 0.75 else 1.0 - score,
            latency_ms=12.0,
            is_violence=score >= 0.75,
        )

    clips = [
        _clip(1, 0, 1, 0.20),
        _clip(2, 1, 2, 0.80),
        _clip(3, 2, 3, 0.92),
        _clip(4, 3, 4, 0.40),
        _clip(5, 4, 5, 0.85),
    ]
    segments = extract_incident_segments(clips, threshold=0.75)

    assert len(segments) == 2
    assert segments[0].start_seconds == 1 and segments[0].end_seconds == 3
    assert segments[0].peak_score == 0.92
    assert segments[0].clip_count == 2
    assert segments[1].clip_count == 1


def test_alert_service_dry_run_and_cooldown() -> None:
    settings = Settings(sms_dry_run=True, sms_cooldown_seconds=60, alert_to_numbers=["+910000000000"])
    svc = AlertService(settings)

    first = svc.send_violence_alert("cam_1", "Gate Cam", 0.88, async_send=False)
    assert first.status == "simulated"

    # Immediate second alert on same camera must hit cooldown
    second = svc.send_violence_alert("cam_1", "Gate Cam", 0.91, async_send=False)
    assert second.status == "cooldown"

    # Different camera has its own independent cooldown
    other = svc.send_violence_alert("cam_2", "Lobby Cam", 0.82, async_send=False)
    assert other.status == "simulated"

    svc.reset_cooldowns()
    after_reset = svc.send_violence_alert("cam_1", "Gate Cam", 0.89, async_send=False)
    assert after_reset.status == "simulated"


def test_history_logger_sqlite_and_pandas_queries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        logger = HistoryLogger(tmp_path / "test.db", tmp_path / "snaps")
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        snap = logger.save_snapshot(dummy_frame, "cam_1")
        assert Path(snap).exists()

        event_id = logger.log_event(
            camera_id="cam_1",
            camera_name="Gate Cam",
            source_type="Live (webcam)",
            label="Violence",
            violence_score=0.91,
            confidence=0.91,
            latency_ms=120.5,
            is_alert=True,
            sms_status="pending",
            snapshot_path=snap,
        )
        logger.update_sms_status(event_id, "simulated", "Dry-run OK")

        logger.log_event(
            camera_id="cam_2",
            camera_name="Lobby Cam",
            source_type="Upload",
            label="Non-Violence",
            violence_score=0.12,
            confidence=0.88,
            is_alert=False,
        )

        all_df = logger.load_history_df()
        assert len(all_df) == 2

        alerts_df = logger.load_history_df(only_alerts=True)
        assert len(alerts_df) == 1
        assert alerts_df.iloc[0]["sms_status"] == "simulated"

        metrics = logger.get_summary_metrics()
        assert metrics["total_events"] == 2
        assert metrics["total_alerts"] == 1
        assert metrics["total_sms"] == 1

        # Verify clear_history removes both SQLite rows and snapshot JPEGs
        deleted_rows, deleted_files = logger.clear_history(delete_snapshots=True)
        assert deleted_rows == 2
        assert deleted_files == 1
        assert not Path(snap).exists()


def test_stats_tracker_and_demo_predictor() -> None:
    settings = Settings()
    demo_model = LoadedModel(
        model=None,
        device="cpu",
        source="Demo",
        dtype_label="mock",
        id2label={0: "non_violence", 1: "violence"},
        is_demo=True,
    )
    predictor = ViolencePredictor(demo_model, settings)
    still_frames = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in range(16)]
    result = predictor.predict_clip(still_frames)
    assert result.is_demo is True
    assert 0.0 <= result.violence_score <= 1.0
    assert result.is_violence is False

    stats = StatsTracker()
    stats.register_camera("cam_1", "Cam 1", "Webcam #0")
    stats.set_status("cam_1", "Running")
    stats.record_prediction("cam_1", "Violence", 0.85, 0.85, 100.0, 2, True, alert_triggered=True)
    summary = stats.get_summary()
    assert summary["active_streams"] == 1
    assert summary["in_alert_streams"] == 1
    assert summary["total_alerts"] == 1
