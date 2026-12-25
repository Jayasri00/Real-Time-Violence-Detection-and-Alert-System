"""Streamlit entry point for the Real-Time Violence Detection & Alert System.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from config.settings import load_settings
from core.model_loader import load_videomae_model
from core.predictor import ViolencePredictor
from core.stats_tracker import StatsTracker
from core.stream_manager import CameraConfig, StreamManager
from services.alert_service import AlertService
from services.history_logger import HistoryLogger
from ui.page_analytics import render_analytics_page
from ui.page_live_monitor import render_live_monitor_page
from ui.page_settings import render_settings_page
from ui.page_upload import render_upload_page

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@st.cache_resource(show_spinner="Loading VideoMAE model (first startup only)...")
def get_stream_manager() -> StreamManager:
    """Initialize shared model, services, and multi-camera manager EXACTLY ONCE."""
    settings = load_settings()
    loaded_model = load_videomae_model(settings, allow_demo_fallback=True)
    predictor = ViolencePredictor(loaded_model, settings)
    alert_service = AlertService(settings)
    history_logger = HistoryLogger(settings.history_db_path, settings.snapshots_dir)
    stats_tracker = StatsTracker(history_len=60)

    manager = StreamManager(
        settings=settings,
        predictor=predictor,
        alert_service=alert_service,
        history_logger=history_logger,
        stats_tracker=stats_tracker,
    )

    # Register a default laptop webcam entry (stopped until the user clicks Start)
    manager.add_camera(
        CameraConfig(
            camera_id="cam_default",
            name="Default Webcam",
            source="0",
            source_type="webcam",
        ),
        auto_start=False,
    )
    return manager


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Violence Detection System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    stream_manager = get_stream_manager()
    loaded_model = stream_manager.predictor.loaded_model

    with st.sidebar:
        st.title("🛡️ Violence Detection")
        st.caption("VideoMAE · PyTorch · OpenCV · Twilio")

        page = st.radio(
            "Navigation",
            [
                "Live Monitor",
                "Video Upload",
                "History & Analytics",
                "Settings",
            ],
        )

        st.divider()
        st.markdown("**System Status**")
        if loaded_model.is_demo:
            st.warning("Mode: Demo (Placeholder)")
        else:
            st.success(f"Model: Ready ({loaded_model.device.upper()})")
        st.caption(f"Source: `{loaded_model.source}`")
        st.caption(f"SMS Dry-Run: **{'ON' if stream_manager.alert_service.dry_run else 'OFF'}**")
        st.caption(f"Threshold: **{stream_manager.threshold:.0%}**")

    if page == "Live Monitor":
        render_live_monitor_page(stream_manager)
    elif page == "Video Upload":
        render_upload_page(stream_manager)
    elif page == "History & Analytics":
        render_analytics_page(stream_manager)
    else:
        render_settings_page(stream_manager)


if __name__ == "__main__":
    main()
