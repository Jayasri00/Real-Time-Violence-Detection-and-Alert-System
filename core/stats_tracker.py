"""Thread-safe real-time statistics tracking for multiple camera streams."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional


@dataclass
class CameraStats:
    """Live metrics snapshot for a single camera stream."""

    camera_id: str
    camera_name: str
    source_label: str
    status: str = "Starting"  # Starting | Running | Reconnecting | Stopped | Error
    capture_fps: float = 0.0
    clips_analyzed: int = 0
    latest_label: str = "Waiting..."
    latest_violence_score: float = 0.0
    latest_confidence: float = 0.0
    latest_latency_ms: float = 0.0
    consecutive_high: int = 0
    in_alert: bool = False
    alerts_triggered: int = 0
    last_prediction_time: Optional[float] = None
    last_error: str = ""
    score_history: list[tuple[float, float]] = field(default_factory=list)


class _MutableCameraStats:
    """Internal mutable container protected by StatsTracker's lock."""

    def __init__(self, camera_id: str, camera_name: str, source_label: str, history_len: int = 60):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.source_label = source_label
        self.status = "Starting"
        self.capture_fps = 0.0
        self.clips_analyzed = 0
        self.latest_label = "Waiting..."
        self.latest_violence_score = 0.0
        self.latest_confidence = 0.0
        self.latest_latency_ms = 0.0
        self.consecutive_high = 0
        self.in_alert = False
        self.alerts_triggered = 0
        self.last_prediction_time: Optional[float] = None
        self.last_error = ""
        self.score_history: Deque[tuple[float, float]] = deque(maxlen=history_len)
        self.recent_scores: Deque[float] = deque(maxlen=10)

    def snapshot(self) -> CameraStats:
        return CameraStats(
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            source_label=self.source_label,
            status=self.status,
            capture_fps=self.capture_fps,
            clips_analyzed=self.clips_analyzed,
            latest_label=self.latest_label,
            latest_violence_score=self.latest_violence_score,
            latest_confidence=self.latest_confidence,
            latest_latency_ms=self.latest_latency_ms,
            consecutive_high=self.consecutive_high,
            in_alert=self.in_alert,
            alerts_triggered=self.alerts_triggered,
            last_prediction_time=self.last_prediction_time,
            last_error=self.last_error,
            score_history=list(self.score_history),
        )


class StatsTracker:
    """Tracks live detection statistics safely across reader, inference, and UI threads."""

    def __init__(self, history_len: int = 60) -> None:
        self._lock = threading.Lock()
        self._history_len = history_len
        self._cameras: dict[str, _MutableCameraStats] = {}
        self._total_clips = 0
        self._total_alerts = 0
        self._started_at = time.time()

    def register_camera(self, camera_id: str, camera_name: str, source_label: str) -> None:
        with self._lock:
            self._cameras[camera_id] = _MutableCameraStats(
                camera_id=camera_id,
                camera_name=camera_name,
                source_label=source_label,
                history_len=self._history_len,
            )

    def remove_camera(self, camera_id: str) -> None:
        with self._lock:
            self._cameras.pop(camera_id, None)

    def set_status(self, camera_id: str, status: str, error: str = "") -> None:
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                return
            cam.status = status
            cam.last_error = error

    def update_fps(self, camera_id: str, fps: float) -> None:
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is not None:
                cam.capture_fps = float(fps)

    def record_prediction(
        self,
        camera_id: str,
        label: str,
        violence_score: float,
        confidence: float,
        latency_ms: float,
        consecutive_high: int,
        in_alert: bool,
        alert_triggered: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                return
            cam.clips_analyzed += 1
            cam.latest_label = label
            cam.latest_violence_score = float(violence_score)
            cam.latest_confidence = float(confidence)
            cam.latest_latency_ms = float(latency_ms)
            cam.consecutive_high = consecutive_high
            cam.in_alert = in_alert
            cam.last_prediction_time = now
            cam.score_history.append((now, float(violence_score)))
            cam.recent_scores.append(float(violence_score))

            self._total_clips += 1
            if alert_triggered:
                cam.alerts_triggered += 1
                self._total_alerts += 1

    def get_camera_stats(self, camera_id: str) -> Optional[CameraStats]:
        with self._lock:
            cam = self._cameras.get(camera_id)
            return cam.snapshot() if cam is not None else None

    def get_all_camera_stats(self) -> list[CameraStats]:
        with self._lock:
            return [cam.snapshot() for cam in self._cameras.values()]

    def get_summary(self) -> dict[str, float | int]:
        """Return aggregate KPIs for the top of the Live Monitor page."""
        with self._lock:
            active_streams = sum(1 for c in self._cameras.values() if c.status == "Running")
            in_alert_streams = sum(1 for c in self._cameras.values() if c.in_alert)
            latencies = [c.latest_latency_ms for c in self._cameras.values() if c.latest_latency_ms > 0]
            avg_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0
            uptime_seconds = max(0.0, time.time() - self._started_at)

            return {
                "active_streams": active_streams,
                "total_streams": len(self._cameras),
                "in_alert_streams": in_alert_streams,
                "total_clips": self._total_clips,
                "total_alerts": self._total_alerts,
                "avg_latency_ms": avg_latency_ms,
                "uptime_seconds": uptime_seconds,
            }
