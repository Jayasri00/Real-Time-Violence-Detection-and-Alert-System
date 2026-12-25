"""Settings page: manage cameras, detection sensitivity, Twilio SMS, and model info."""

from __future__ import annotations

import uuid

import streamlit as st

from core.stream_manager import CameraConfig, StreamManager


def render_settings_page(stream_manager: StreamManager) -> None:
    """Render configuration panels for cameras, thresholds, SMS alerts, and model status."""
    st.header("System Settings")

    tab_cams, tab_detect, tab_sms, tab_model = st.tabs(
        ["Camera Sources", "Detection Tuning", "Twilio SMS Alerts", "Model Status"]
    )

    # --- Cameras ---
    with tab_cams:
        st.subheader("Configured Live Streams")
        cameras = stream_manager.list_cameras()
        if not cameras:
            st.info("No cameras added yet.")
        else:
            for cfg in cameras:
                with st.container(border=True):
                    c1, c2, c3 = st.columns([3, 2, 1])
                    c1.markdown(f"**{cfg.name}** (`{cfg.camera_id}`)")
                    c2.caption(f"Type: `{cfg.source_type}` · Source: `{cfg.display_source}`")
                    if c3.button("Remove", key=f"rem_{cfg.camera_id}", use_container_width=True):
                        stream_manager.remove_camera(cfg.camera_id)
                        st.success(f"Removed {cfg.name}.")
                        st.rerun()

        st.markdown("#### Add a Camera Source")
        with st.form("add_camera_form", clear_on_submit=True):
            f1, f2 = st.columns(2)
            cam_name = f1.text_input("Display Name", placeholder="e.g., Main Gate CCTV")
            source_type = f2.selectbox(
                "Source Type",
                options=["webcam", "rtsp", "video_file"],
                format_func=lambda v: {
                    "webcam": "USB / Built-in Webcam (0, 1, ...)",
                    "rtsp": "RTSP / IP CCTV Stream URL",
                    "video_file": "Sample Video Loop (Simulated CCTV)",
                }[v],
            )
            source_value = st.text_input(
                "Source Value",
                value="0",
                help="Webcam: '0' or '1' | RTSP: 'rtsp://user:pass@ip:554/stream' | Video file: full path to .mp4",
            )
            auto_start = st.checkbox("Start immediately after adding", value=False)
            submitted = st.form_submit_button("Add Camera", type="primary")
            if submitted:
                if not cam_name.strip() or not source_value.strip():
                    st.error("Please enter both a Display Name and a Source Value.")
                else:
                    cam_id = f"cam_{uuid.uuid4().hex[:6]}"
                    try:
                        stream_manager.add_camera(
                            CameraConfig(
                                camera_id=cam_id,
                                name=cam_name.strip(),
                                source=source_value.strip(),
                                source_type=source_type,
                            ),
                            auto_start=auto_start,
                        )
                        st.success(f"Added camera '{cam_name.strip()}'.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    # --- Detection Tuning ---
    with tab_detect:
        st.subheader("Detection Sensitivity & Speed")
        st.caption(
            "Because the RWF-2000 model favors high recall (91.5%) over precision (69.8%), "
            "using **smoothing** and **consecutive-clip confirmation** helps filter false alarms."
        )
        with st.form("tuning_form"):
            t1, t2 = st.columns(2)
            threshold = t1.slider(
                "Violence Threshold",
                min_value=0.30,
                max_value=0.95,
                value=float(stream_manager.threshold),
                step=0.05,
            )
            smoothing_window = t2.slider(
                "Score Smoothing Window (clips)",
                min_value=1,
                max_value=7,
                value=int(stream_manager.smoothing_window),
                step=1,
            )
            t3, t4 = st.columns(2)
            consecutive_req = t3.slider(
                "Consecutive High Clips Required for Alert",
                min_value=1,
                max_value=5,
                value=int(stream_manager.consecutive_required),
                step=1,
            )
            interval_sec = t4.slider(
                "Live Inference Interval per Camera (seconds)",
                min_value=0.5,
                max_value=5.0,
                value=float(stream_manager.inference_interval),
                step=0.25,
                help="On CPU-only laptops, 1.5–2.5 s keeps streams responsive.",
            )
            if st.form_submit_button("Apply Detection Settings", type="primary"):
                stream_manager.update_detection_params(
                    threshold=threshold,
                    smoothing_window=smoothing_window,
                    consecutive_required=consecutive_req,
                    inference_interval=interval_sec,
                )
                st.success("Updated live detection settings.")
                st.rerun()

    # --- Twilio SMS ---
    with tab_sms:
        alert_svc = stream_manager.alert_service
        st.subheader("Twilio SMS Alert Configuration")

        if alert_svc.has_credentials:
            st.success("Twilio credentials loaded from `.env` / secrets.")
        else:
            st.warning(
                "Twilio credentials not found (real SMS disabled). "
                "Copy `.env.example` to `.env` or set cloud secrets (`TWILIO_ACCOUNT_SID`, "
                "`TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`)."
            )

        admin_unlocked = True
        if stream_manager.settings.is_admin_protected:
            entered_pw = st.text_input(
                "Admin Password (required to change live SMS settings or send test SMS)",
                type="password",
                key="sms_admin_pw",
            )
            admin_unlocked = entered_pw == stream_manager.settings.admin_password
            if entered_pw and not admin_unlocked:
                st.error("Incorrect admin password.")

        with st.form("sms_form"):
            dry_run = st.checkbox(
                "Dry-Run Mode (simulate SMS without spending Twilio credits)",
                value=alert_svc.dry_run,
            )
            cooldown = st.number_input(
                "Cooldown per camera (seconds)",
                min_value=5,
                max_value=3600,
                value=int(alert_svc.cooldown_seconds),
                step=15,
            )
            recipients_text = st.text_input(
                "Recipient Phone Numbers (comma-separated, E.164 format)",
                value=", ".join(alert_svc.to_numbers),
                placeholder="+91XXXXXXXXXX, +1XXXXXXXXXX",
            )
            if st.form_submit_button("Save SMS Settings", type="primary", disabled=not admin_unlocked):
                parsed = [n.strip() for n in recipients_text.split(",") if n.strip()]
                alert_svc.update_config(
                    dry_run=dry_run,
                    cooldown_seconds=int(cooldown),
                    to_numbers=parsed,
                )
                st.success("SMS settings updated.")
                st.rerun()

        b1, b2 = st.columns(2)
        if b1.button("Send Test SMS", disabled=not admin_unlocked, use_container_width=True):
            outcome = alert_svc.send_test_alert()
            if outcome.status == "sent":
                st.success(f"Sent: {outcome.detail}")
            elif outcome.status == "simulated":
                st.info(f"Simulated: {outcome.detail}\n\n`{outcome.message}`")
            else:
                st.error(f"{outcome.status}: {outcome.detail}")

        if b2.button("Reset Alert Cooldowns", disabled=not admin_unlocked, use_container_width=True):
            alert_svc.reset_cooldowns()
            st.success("All camera cooldown timers cleared.")

    # --- Model Info ---
    with tab_model:
        lm = stream_manager.predictor.loaded_model
        st.subheader("Loaded Model Details")
        st.json(
            {
                "source": lm.source,
                "device": lm.device,
                "precision": lm.dtype_label,
                "is_demo_mode": lm.is_demo,
                "classes": lm.id2label,
                "num_frames_per_clip": stream_manager.settings.num_frames,
                "input_resolution": f"{stream_manager.settings.image_size}x{stream_manager.settings.image_size}",
                "model_directory": str(stream_manager.settings.model_dir),
                "local_weights_found": stream_manager.settings.has_local_model,
            }
        )
        if lm.error_message:
            st.error(f"Load fallback reason: {lm.error_message}")
