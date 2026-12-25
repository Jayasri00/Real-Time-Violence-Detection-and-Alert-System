"""OpenCV video processing module for uploaded videos.

Reads an uploaded video file in forward-ordered 16-frame clips, scores each clip
with ViolencePredictor, groups consecutive high-confidence clips into timestamped
incident segments, and optionally writes an annotated MP4 preview video.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from core.predictor import ViolencePredictor


@dataclass
class VideoMetadata:
    """Basic technical properties of an uploaded video."""

    path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


@dataclass
class ClipPrediction:
    """One clip-level classification along the uploaded video's timeline."""

    clip_index: int
    start_seconds: float
    end_seconds: float
    frame_index: int
    raw_violence_score: float
    smoothed_violence_score: float
    label: str
    confidence: float
    latency_ms: float
    is_violence: bool
    thumbnail_bgr: Optional[np.ndarray] = None


@dataclass
class IncidentSegment:
    """Continuous range of timestamps where violence was detected."""

    segment_index: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    peak_score: float
    avg_score: float
    clip_count: int


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect an uploaded video file without decoding every frame."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0  # Safe fallback for videos missing FPS metadata
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=path,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_seconds=duration,
        )
    finally:
        cap.release()


def _annotate_frame(
    frame: np.ndarray,
    label: str,
    score: float,
    threshold: float,
    timestamp_sec: float,
) -> np.ndarray:
    """Draw border and readable score overlay onto a copy of a frame."""
    out = frame.copy()
    is_high = score >= threshold
    is_warn = score >= (threshold * 0.67) and not is_high
    color = (40, 40, 235) if is_high else ((0, 165, 255) if is_warn else (45, 190, 75))

    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 6)
    banner_h = min(46, max(32, h // 10))
    cv2.rectangle(out, (0, 0), (w, banner_h), (20, 20, 20), -1)

    text = f"{label.upper()} | Violence: {score * 100:.1f}% | t={timestamp_sec:.1f}s"
    cv2.putText(
        out,
        text,
        (12, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    return out


def extract_incident_segments(
    predictions: list[ClipPrediction],
    threshold: float,
) -> list[IncidentSegment]:
    """Merge adjacent flagged clips into readable incident time ranges."""
    segments: list[IncidentSegment] = []
    current: list[ClipPrediction] = []

    def flush() -> None:
        if not current:
            return
        scores = [c.smoothed_violence_score for c in current]
        start = current[0].start_seconds
        end = current[-1].end_seconds
        segments.append(
            IncidentSegment(
                segment_index=len(segments) + 1,
                start_seconds=start,
                end_seconds=end,
                duration_seconds=max(0.0, end - start),
                peak_score=float(max(scores)),
                avg_score=float(np.mean(scores)),
                clip_count=len(current),
            )
        )
        current.clear()

    for pred in predictions:
        if pred.smoothed_violence_score >= threshold:
            current.append(pred)
        else:
            flush()
    flush()
    return segments


def process_uploaded_video(
    video_path: str | Path,
    predictor: ViolencePredictor,
    threshold: float = 0.75,
    stride_seconds: float = 1.0,
    clip_window_seconds: float = 1.5,
    smoothing_window: int = 3,
    output_annotated_path: Optional[str | Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> tuple[VideoMetadata, list[ClipPrediction], list[IncidentSegment], Optional[Path]]:
    """Scan an uploaded video using sliding forward clips and return all predictions.

    Args:
        video_path: Path to the uploaded video file.
        predictor: Shared ViolencePredictor instance.
        threshold: Violence probability threshold in [0, 1].
        stride_seconds: How often to score a clip (e.g., every 1.0 s).
        clip_window_seconds: Time span represented by each 16-frame clip.
        smoothing_window: Moving average window size across clip scores.
        output_annotated_path: Optional path to save an annotated MP4 output.
        progress_callback: Optional ``fn(progress_0_to_1, status_text)``.
    """
    meta = get_video_metadata(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    stride_frames = max(1, int(round(meta.fps * max(0.25, stride_seconds))))
    window_frames = max(16, int(round(meta.fps * max(0.5, clip_window_seconds))))

    buffer: deque[np.ndarray] = deque(maxlen=window_frames)
    recent_scores: deque[float] = deque(maxlen=max(1, smoothing_window))
    predictions: list[ClipPrediction] = []

    writer: Optional[cv2.VideoWriter] = None
    saved_output_path: Optional[Path] = None
    if output_annotated_path is not None:
        saved_output_path = Path(output_annotated_path)
        saved_output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(saved_output_path), fourcc, meta.fps, (meta.width, meta.height))

    latest_label = "Scanning..."
    latest_score = 0.0
    frame_idx = 0
    clip_idx = 0
    next_score_frame = min(window_frames, max(16, meta.frame_count)) if meta.frame_count > 0 else window_frames

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            buffer.append(frame)
            frame_idx += 1

            should_score = frame_idx >= next_score_frame and len(buffer) >= 8
            if should_score:
                result = predictor.predict_clip(list(buffer), threshold=threshold)
                recent_scores.append(result.violence_score)
                smoothed = float(np.mean(recent_scores))
                is_violence = smoothed >= threshold
                latest_score = smoothed
                latest_label = (
                    predictor.settings.label_violence
                    if is_violence
                    else predictor.settings.label_non_violence
                )

                end_sec = frame_idx / meta.fps
                start_sec = max(0.0, (frame_idx - len(buffer)) / meta.fps)
                thumb = cv2.resize(frame, (320, 180)) if is_violence else None

                clip_idx += 1
                predictions.append(
                    ClipPrediction(
                        clip_index=clip_idx,
                        start_seconds=start_sec,
                        end_seconds=end_sec,
                        frame_index=frame_idx,
                        raw_violence_score=result.violence_score,
                        smoothed_violence_score=smoothed,
                        label=latest_label,
                        confidence=smoothed if is_violence else (1.0 - smoothed),
                        latency_ms=result.latency_ms,
                        is_violence=is_violence,
                        thumbnail_bgr=thumb,
                    )
                )
                next_score_frame = frame_idx + stride_frames

                if progress_callback and meta.frame_count > 0:
                    pct = min(0.99, frame_idx / meta.frame_count)
                    progress_callback(
                        pct,
                        f"Analyzed clip #{clip_idx} ({end_sec:.1f}s / {meta.duration_seconds:.1f}s)",
                    )

            if writer is not None:
                annotated = _annotate_frame(
                    frame,
                    label=latest_label,
                    score=latest_score,
                    threshold=threshold,
                    timestamp_sec=frame_idx / meta.fps,
                )
                writer.write(annotated)

        # Handle very short videos where fewer than window_frames were read
        if not predictions and len(buffer) >= 2:
            result = predictor.predict_clip(list(buffer), threshold=threshold)
            is_violence = result.violence_score >= threshold
            predictions.append(
                ClipPrediction(
                    clip_index=1,
                    start_seconds=0.0,
                    end_seconds=frame_idx / meta.fps,
                    frame_index=frame_idx,
                    raw_violence_score=result.violence_score,
                    smoothed_violence_score=result.violence_score,
                    label=result.label,
                    confidence=result.confidence,
                    latency_ms=result.latency_ms,
                    is_violence=is_violence,
                    thumbnail_bgr=cv2.resize(buffer[-1], (320, 180)) if is_violence else None,
                )
            )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if progress_callback:
        progress_callback(1.0, f"Completed! {len(predictions)} clips analyzed.")

    segments = extract_incident_segments(predictions, threshold=threshold)
    return meta, predictions, segments, saved_output_path
