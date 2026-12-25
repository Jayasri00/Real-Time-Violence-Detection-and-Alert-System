"""SQLite-backed detection history logger with Pandas DataFrame helpers.

Why SQLite instead of plain CSV?
- Built directly into Python (zero extra server setup).
- Safe when multiple live CCTV camera threads write events at the same time.
- Loads straight into Pandas with one line for Plotly analytics & CSV export.
"""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd


class HistoryLogger:
    """Thread-safe persistent event log backed by SQLite."""

    def __init__(self, db_path: str | Path, snapshots_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS detections (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            timestamp TEXT NOT NULL,
                            camera_id TEXT NOT NULL,
                            camera_name TEXT NOT NULL,
                            source_type TEXT NOT NULL,
                            label TEXT NOT NULL,
                            violence_score REAL NOT NULL,
                            confidence REAL NOT NULL,
                            latency_ms REAL NOT NULL,
                            is_alert INTEGER NOT NULL DEFAULT 0,
                            sms_status TEXT NOT NULL DEFAULT 'none',
                            snapshot_path TEXT DEFAULT '',
                            notes TEXT DEFAULT ''
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_detections_camera ON detections(camera_id)"
                    )

    def save_snapshot(self, frame_bgr: np.ndarray, camera_id: str) -> str:
        """Save an alert frame thumbnail as JPEG and return its absolute path string."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_cam = "".join(c if c.isalnum() or c in "-_" else "_" for c in camera_id)
        file_path = self.snapshots_dir / f"{safe_cam}_{ts}.jpg"
        resized = cv2.resize(frame_bgr, (480, 270)) if frame_bgr.shape[1] > 480 else frame_bgr
        cv2.imwrite(str(file_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return str(file_path)

    def log_event(
        self,
        camera_id: str,
        camera_name: str,
        source_type: str,
        label: str,
        violence_score: float,
        confidence: float,
        latency_ms: float = 0.0,
        is_alert: bool = False,
        sms_status: str = "none",
        snapshot_path: str = "",
        notes: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert one detection event row and return its new primary key ID."""
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO detections (
                            timestamp, camera_id, camera_name, source_type,
                            label, violence_score, confidence, latency_ms,
                            is_alert, sms_status, snapshot_path, notes
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ts,
                            camera_id,
                            camera_name,
                            source_type,
                            label,
                            float(violence_score),
                            float(confidence),
                            float(latency_ms),
                            1 if is_alert else 0,
                            sms_status,
                            snapshot_path,
                            notes,
                        ),
                    )
                    return int(cursor.lastrowid)

    def update_sms_status(self, event_id: int, sms_status: str, notes: str = "") -> None:
        """Update SMS delivery result after an async background send finishes."""
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                with conn:
                    if notes:
                        conn.execute(
                            "UPDATE detections SET sms_status = ?, notes = ? WHERE id = ?",
                            (sms_status, notes, int(event_id)),
                        )
                    else:
                        conn.execute(
                            "UPDATE detections SET sms_status = ? WHERE id = ?",
                            (sms_status, int(event_id)),
                        )

    def load_history_df(
        self,
        limit: int = 1000,
        camera_name: Optional[str] = None,
        only_alerts: bool = False,
        source_type: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load detection history straight into a Pandas DataFrame for analytics."""
        clauses: list[str] = []
        params: list[object] = []

        if camera_name and camera_name != "All":
            clauses.append("camera_name = ?")
            params.append(camera_name)
        if only_alerts:
            clauses.append("is_alert = 1")
        if source_type and source_type != "All":
            clauses.append("source_type = ?")
            params.append(source_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM detections {where_sql} ORDER BY timestamp DESC, id DESC LIMIT ?"
        params.append(int(limit))

        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["is_alert"] = df["is_alert"].astype(bool)
        return df

    def get_distinct_cameras(self) -> list[str]:
        """Return unique camera names recorded in history."""
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT DISTINCT camera_name FROM detections ORDER BY camera_name"
                ).fetchall()
        return [str(r["camera_name"]) for r in rows]

    def get_summary_metrics(self) -> dict[str, int | float]:
        """Return lifetime totals for KPI cards."""
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_events,
                        SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END) AS total_alerts,
                        SUM(CASE WHEN sms_status IN ('sent', 'simulated') THEN 1 ELSE 0 END) AS total_sms,
                        AVG(violence_score) AS avg_score
                    FROM detections
                    """
                ).fetchone()
        return {
            "total_events": int(row["total_events"] or 0),
            "total_alerts": int(row["total_alerts"] or 0),
            "total_sms": int(row["total_sms"] or 0),
            "avg_score": float(row["avg_score"] or 0.0),
        }

    def clear_history(self, delete_snapshots: bool = True) -> tuple[int, int]:
        """Delete all logged events and optionally remove saved snapshot JPEGs.

        Returns:
            tuple: ``(deleted_db_rows, deleted_snapshot_files)``
        """
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                with conn:
                    cursor = conn.execute("DELETE FROM detections")
                    deleted_rows = int(cursor.rowcount or 0)

        deleted_files = 0
        if delete_snapshots and self.snapshots_dir.exists():
            for img_path in self.snapshots_dir.glob("*.jpg"):
                try:
                    img_path.unlink()
                    deleted_files += 1
                except OSError:
                    pass
        return deleted_rows, deleted_files
