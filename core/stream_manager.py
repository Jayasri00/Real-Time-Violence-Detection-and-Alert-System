"""Multi-camera live stream manager using background threads + one shared model.

Architecture:
  [Cam 1 Thread] -> bounded frame deque -\
  [Cam 2 Thread] -> bounded frame deque ---> [ONE Inference Worker Thread] -> Shared VideoMAE
  [Cam N Thread] -> bounded frame deque -/            |
                                           smoothing + K-clip confirm
                                                      |
                                         [SQLite History + Snapshot + Twilio SMS]

Why this works so well:
- Reading frames never blocks the Streamlit UI or waits for PyTorch.
- Only ONE copy of the 329 MB VideoMAE model stays in RAM/GPU memory.
- Looping video files can act as simulated CCTV streams for easy local testing.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import cv2
import numpy as np

from config.settings import Settings
from core.predictor import ViolencePredictor
from core.stats_tracker import StatsTracker
from services.alert_service import AlertOutcome, AlertService
from services.history_logger import HistoryLogger

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """User-configurable live video source."""

    camera_id: str
    name: str
    source: str  # "0", "1" for webcam; "rtsp://..." for CCTV; file path for loop test
    source_type: str = "webcam"  # "webcam" | "rtsp" | "video_file"
    enabled: bool = True

    @property
    def display_source(self) -> str:
        if self.source_type == "webcam":
            return f"Webcam #{self.source}"
        if self.source_type == "rtsp":
            # Mask credentials if present in RTSP URL
            if "@" in self.source and "://" in self.source:
                scheme, rest = self.source.split("://", 1)
                return f"{scheme}://***@{rest.split('@', 1)[1]}"
            return self.source
        return self.source.split("\\")[-1].split("/")[-1]


class _CameraReader:
    """Background thread capturing frames continuously from one OpenCV source."""

    def __init__(
        self,
        config: CameraConfig,
        settings: Settings,
        stats: StatsTracker,
    ) -> None:
        self.config = config
        self.settings = settings
        self.stats = stats

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._buffer: Deque[np.ndarray] = deque(maxlen=settings.frame_buffer_size)
        self._latest_frame: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None

        # Per-camera temporal smoothing & alert confirmation state
        self.recent_scores: Deque[float] = deque(maxlen=max(1, settings.smoothing_window))
        self.consecutive_high: int = 0
        self.in_alert: bool = False
        self.last_inference_ts: float = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"cam-reader-{self.config.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.stats.set_status(self.config.camera_id, "Stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_clip_buffer(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._buffer)

    def _open_capture(self) -> cv2.VideoCapture:
        if self.config.source_type == "webcam":
            index = int(self.config.source)
            # DirectShow tends to open faster & cleaner on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(index)
            return cap
        return cv2.VideoCapture(self.config.source)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.stats.set_status(self.config.camera_id, "Starting")
            cap: Optional[cv2.VideoCapture] = None
            try:
                cap = self._open_capture()
                if not cap.isOpened():
                    self.stats.set_status(
                        self.config.camera_id,
                        "Reconnecting",
                        error=f"Cannot open source: {self.config.display_source}",
                    )
                    if self.config.source_type == "video_file":
                        self.stats.set_status(
                            self.config.camera_id,
                            "Error",
                            error=f"Video file not found or unreadable: {self.config.display_source}",
                        )
                        return
                    self._stop_event.wait(self.settings.reconnect_delay_seconds)
                    continue

                self.stats.set_status(self.config.camera_id, "Running")
                source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                pace_delay = (1.0 / source_fps) if (self.config.source_type == "video_file" and source_fps > 1.0) else 0.0

                frame_counter = 0
                fps_window_start = time.monotonic()

                while not self._stop_event.is_set():
                    t0 = time.monotonic()
                    ret, frame = cap.read()
                    if not ret:
                        if self.config.source_type == "video_file":
                            # Loop sample video seamlessly to simulate a live CCTV feed
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        self.stats.set_status(
                            self.config.camera_id,
                            "Reconnecting",
                            error="Stream dropped; attempting reconnect...",
                        )
                        break

                    with self._lock:
                        self._latest_frame = frame
                        self._buffer.append(frame)

                    frame_counter += 1
                    elapsed_fps = time.monotonic() - fps_window_start
                    if elapsed_fps >= 1.0:
                        self.stats.update_fps(self.config.camera_id, frame_counter / elapsed_fps)
                        frame_counter = 0
                        fps_window_start = time.monotonic()

                    if pace_delay > 0:
                        spent = time.monotonic() - t0
                        wait_for = pace_delay - spent
                        if wait_for > 0:
                            self._stop_event.wait(wait_for)
            except Exception as exc:
                logger.warning("Reader error on %s: %s", self.config.camera_id, exc)
                self.stats.set_status(self.config.camera_id, "Error", error=str(exc))
                self._stop_event.wait(self.settings.reconnect_delay_seconds)
            finally:
                if cap is not None:
                    cap.release()

            if not self._stop_event.is_set() and self.config.source_type != "video_file":
                self._stop_event.wait(self.settings.reconnect_delay_seconds)


class StreamManager:
    """Coordinates multiple live cameras and runs round-robin inference on one model."""

    def __init__(
        self,
        settings: Settings,
        predictor: ViolencePredictor,
        alert_service: AlertService,
        history_logger: HistoryLogger,
        stats_tracker: StatsTracker,
    ) -> None:
        self.settings = settings
        self.predictor = predictor
        self.alert_service = alert_service
        self.history_logger = history_logger
        self.stats = stats_tracker

        self._lock = threading.Lock()
        self._readers: dict[str, _CameraReader] = {}
        self._configs: dict[str, CameraConfig] = {}

        # Dynamic detection tuning (editable live from Settings / Live Monitor)
        self.threshold: float = settings.violence_threshold
        self.smoothing_window: int = settings.smoothing_window
        self.consecutive_required: int = settings.consecutive_alerts_required
        self.inference_interval: float = settings.inference_interval_seconds

        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    def update_detection_params(
        self,
        threshold: Optional[float] = None,
        smoothing_window: Optional[int] = None,
        consecutive_required: Optional[int] = None,
        inference_interval: Optional[float] = None,
    ) -> None:
        with self._lock:
            if threshold is not None:
                self.threshold = float(threshold)
            if smoothing_window is not None:
                self.smoothing_window = max(1, int(smoothing_window))
                for reader in self._readers.values():
                    prev = list(reader.recent_scores)
                    reader.recent_scores = deque(prev, maxlen=self.smoothing_window)
            if consecutive_required is not None:
                self.consecutive_required = max(1, int(consecutive_required))
            if inference_interval is not None:
                self.inference_interval = max(0.3, float(inference_interval))

    def list_cameras(self) -> list[CameraConfig]:
        with self._lock:
            return list(self._configs.values())

    def add_camera(self, config: CameraConfig, auto_start: bool = False) -> None:
        with self._lock:
            if config.camera_id in self._configs:
                raise ValueError(f"Camera ID '{config.camera_id}' already exists.")
            if len(self._configs) >= self.settings.max_live_cameras:
                raise ValueError(
                    f"Maximum of {self.settings.max_live_cameras} live cameras reached."
                )
            self._configs[config.camera_id] = config
            self._readers[config.camera_id] = _CameraReader(config, self.settings, self.stats)
            self.stats.register_camera(config.camera_id, config.name, config.display_source)
            self.stats.set_status(config.camera_id, "Stopped")

        if auto_start:
            self.start_camera(config.camera_id)

    def remove_camera(self, camera_id: str) -> None:
        self.stop_camera(camera_id)
        with self._lock:
            self._readers.pop(camera_id, None)
            self._configs.pop(camera_id, None)
            self.stats.remove_camera(camera_id)

    def start_camera(self, camera_id: str) -> None:
        with self._lock:
            reader = self._readers.get(camera_id)
        if reader is None:
            return
        reader.start()
        self._ensure_worker_running()

    def stop_camera(self, camera_id: str) -> None:
        with self._lock:
            reader = self._readers.get(camera_id)
        if reader is not None:
            reader.stop()

    def start_all(self) -> None:
        with self._lock:
            camera_ids = [cid for cid, cfg in self._configs.items() if cfg.enabled]
        for cid in camera_ids:
            self.start_camera(cid)

    def stop_all(self) -> None:
        with self._lock:
            camera_ids = list(self._readers.keys())
        for cid in camera_ids:
            self.stop_camera(cid)
        self._worker_stop.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

    def is_any_running(self) -> bool:
        with self._lock:
            return any(r.is_running() for r in self._readers.values())

    def get_latest_frame(self, camera_id: str) -> Optional[np.ndarray]:
        with self._lock:
            reader = self._readers.get(camera_id)
        return None if reader is None else reader.get_latest_frame()

    def _ensure_worker_running(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(
                target=self._inference_loop,
                name="shared-videomae-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _inference_loop(self) -> None:
        """Round-robin worker invoking the single shared VideoMAE model across cameras."""
        while not self._worker_stop.is_set():
            with self._lock:
                readers = list(self._readers.values())
                interval = self.inference_interval
                threshold = self.threshold
                consecutive_req = self.consecutive_required

            did_work = False
            now = time.monotonic()

            for reader in readers:
                if self._worker_stop.is_set():
                    break
                if not reader.is_running():
                    continue
                if (now - reader.last_inference_ts) < interval:
                    continue

                clip = reader.get_clip_buffer()
                if len(clip) < 8:
                    continue

                did_work = True
                reader.last_inference_ts = time.monotonic()

                try:
                    result = self.predictor.predict_clip(clip, threshold=threshold)
                except Exception as exc:
                    logger.exception("Inference error on %s: %s", reader.config.camera_id, exc)
                    continue

                reader.recent_scores.append(result.violence_score)
                smoothed_score = float(np.mean(reader.recent_scores))

                if smoothed_score >= threshold:
                    reader.consecutive_high += 1
                else:
                    reader.consecutive_high = 0

                was_in_alert = reader.in_alert
                confirmed_alert = reader.consecutive_high >= consecutive_req
                reader.in_alert = confirmed_alert
                newly_triggered = confirmed_alert and not was_in_alert

                label = (
                    self.settings.label_violence
                    if smoothed_score >= threshold
                    else self.settings.label_non_violence
                )
                confidence = smoothed_score if smoothed_score >= threshold else (1.0 - smoothed_score)

                self.stats.record_prediction(
                    camera_id=reader.config.camera_id,
                    label=label,
                    violence_score=smoothed_score,
                    confidence=confidence,
                    latency_ms=result.latency_ms,
                    consecutive_high=reader.consecutive_high,
                    in_alert=confirmed_alert,
                    alert_triggered=newly_triggered,
                )

                # Log confirmed alerts (with snapshot + SMS) and periodic normal/warning samples
                if newly_triggered:
                    snapshot_path = self.history_logger.save_snapshot(
                        clip[-1], reader.config.camera_id
                    )
                    event_id = self.history_logger.log_event(
                        camera_id=reader.config.camera_id,
                        camera_name=reader.config.name,
                        source_type=f"Live ({reader.config.source_type})",
                        label=self.settings.label_violence,
                        violence_score=smoothed_score,
                        confidence=confidence,
                        latency_ms=result.latency_ms,
                        is_alert=True,
                        sms_status="pending",
                        snapshot_path=snapshot_path,
                        notes=f"Confirmed after {reader.consecutive_high} consecutive clips",
                    )

                    def _on_sms_done(outcome: AlertOutcome, eid: int = event_id) -> None:
                        self.history_logger.update_sms_status(eid, outcome.status, outcome.detail)

                    self.alert_service.send_violence_alert(
                        camera_id=reader.config.camera_id,
                        camera_name=reader.config.name,
                        violence_score=smoothed_score,
                        async_send=True,
                        on_complete=_on_sms_done,
                    )
                elif smoothed_score >= self.settings.warning_threshold:
                    # Log elevated scores without triggering SMS so analytics captures near-misses
                    self.history_logger.log_event(
                        camera_id=reader.config.camera_id,
                        camera_name=reader.config.name,
                        source_type=f"Live ({reader.config.source_type})",
                        label=label,
                        violence_score=smoothed_score,
                        confidence=confidence,
                        latency_ms=result.latency_ms,
                        is_alert=False,
                        sms_status="none",
                        notes="Warning-level clip",
                    )

            if not did_work:
                self._worker_stop.wait(0.15)
