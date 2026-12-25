"""Live Multi-Camera / CCTV Monitoring dashboard page."""

from __future__ import annotations

import streamlit as st

from core.stream_manager import StreamManager
from ui.components import build_mini_sparkline, draw_live_overlay, make_placeholder_frame


def render_live_monitor_page(stream_manager: StreamManager) -> None:
    """Render controls, live KPIs, and auto-refreshing multi-camera grid."""
    st.header("Live Multi-Camera Monitor")
    st.caption(
        "Monitor multiple USB webcams, RTSP CCTV streams, or looping sample videos simultaneously "
        "using one shared VideoMAE model."
    )

    if stream_manager.predictor.loaded_model.is_demo:
        st.warning(
            "Running in **Demo Mode** (motion-based placeholder scores). "
            "Install PyTorch/Transformers and place your trained weights in `data/models/videomae/` "
            "for real VideoMAE predictions."
        )

    cameras = stream_manager.list_cameras()
    if not cameras:
        st.info(
            "No cameras configured yet. Go to **Settings → Camera Sources** to add a webcam, "
            "RTSP CCTV stream, or sample video loop."
        )
        return

    # Top global controls
    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2])
    with ctrl1:
        if st.button("Start All Cameras", type="primary", use_container_width=True):
            stream_manager.start_all()
    with ctrl2:
        if st.button("Stop All Cameras", use_container_width=True):
            stream_manager.stop_all()
    with ctrl3:
        st.caption(
            f"Threshold: **{stream_manager.threshold:.0%}** · "
            f"Confirm after **{stream_manager.consecutive_required}** consecutive clips · "
            f"Interval: **{stream_manager.inference_interval:.1f}s** · "
            f"SMS Dry-Run: **{'ON' if stream_manager.alert_service.dry_run else 'OFF'}**"
        )

    @st.fragment(run_every="1s")
    def _live_panel() -> None:
        summary = stream_manager.stats.get_summary()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Active Cameras", f"{summary['active_streams']} / {summary['total_streams']}")
        k2.metric("In Alert", int(summary["in_alert_streams"]))
        k3.metric("Clips Analyzed", int(summary["total_clips"]))
        k4.metric("Alerts Triggered", int(summary["total_alerts"]))
        k5.metric("Avg Latency", f"{summary['avg_latency_ms']:.0f} ms")

        if summary["in_alert_streams"] > 0:
            st.error("VIOLENCE ALERT ACTIVE on one or more camera streams! Check feeds below.")

        st.divider()

        cam_list = stream_manager.list_cameras()
        cols_per_row = 1 if len(cam_list) == 1 else 2

        for row_start in range(0, len(cam_list), cols_per_row):
            row_cams = cam_list[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, cfg in zip(cols, row_cams):
                with col:
                    cam_stats = stream_manager.stats.get_camera_stats(cfg.camera_id)
                    if cam_stats is None:
                        continue

                    status_icon = {
                        "Running": "🟢",
                        "Starting": "🟡",
                        "Reconnecting": "🟠",
                        "Error": "🔴",
                        "Stopped": "⚪",
                    }.get(cam_stats.status, "⚪")

                    with st.container(border=True):
                        head_l, head_r = st.columns([3, 1])
                        head_l.markdown(f"**{status_icon} {cfg.name}**  \n`{cfg.display_source}`")
                        with head_r:
                            if cam_stats.status in {"Running", "Starting", "Reconnecting"}:
                                if st.button("Stop", key=f"stop_{cfg.camera_id}", use_container_width=True):
                                    stream_manager.stop_camera(cfg.camera_id)
                            else:
                                if st.button("Start", key=f"start_{cfg.camera_id}", use_container_width=True):
                                    stream_manager.start_camera(cfg.camera_id)

                        frame_bgr = stream_manager.get_latest_frame(cfg.camera_id)
                        if frame_bgr is not None and cam_stats.status == "Running":
                            display_rgb = draw_live_overlay(
                                frame_bgr=frame_bgr,
                                camera_name=cfg.name,
                                label=cam_stats.latest_label,
                                violence_score=cam_stats.latest_violence_score,
                                threshold=stream_manager.threshold,
                                warning_threshold=stream_manager.settings.warning_threshold,
                                in_alert=cam_stats.in_alert,
                                fps=cam_stats.capture_fps,
                            )
                        else:
                            msg = cam_stats.last_error or f"Status: {cam_stats.status} - click Start"
                            display_rgb = make_placeholder_frame(cfg.name, msg)

                        st.image(display_rgb, use_container_width=True)

                        # Confidence progress bar & live stats
                        score = cam_stats.latest_violence_score
                        st.progress(
                            min(1.0, max(0.0, score)),
                            text=(
                                f"Violence Probability: {score * 100:.1f}%  |  "
                                f"Label: {cam_stats.latest_label}  |  "
                                f"Confidence: {cam_stats.latest_confidence * 100:.1f}%"
                            ),
                        )

                        m1, m2, m3 = st.columns(3)
                        m1.caption(f"Clips: **{cam_stats.clips_analyzed}**")
                        m2.caption(f"Latency: **{cam_stats.latest_latency_ms:.0f} ms**")
                        m3.caption(f"Alerts: **{cam_stats.alerts_triggered}**")

                        if cam_stats.score_history:
                            st.plotly_chart(
                                build_mini_sparkline(
                                    cam_stats.score_history,
                                    threshold=stream_manager.threshold,
                                ),
                                use_container_width=True,
                                config={"displayModeBar": False},
                                key=f"spark_{cfg.camera_id}_{cam_stats.clips_analyzed}",
                            )

    _live_panel()
