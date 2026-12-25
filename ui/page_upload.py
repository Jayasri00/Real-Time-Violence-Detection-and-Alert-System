"""Video Upload & Prediction page with Plotly confidence timeline & segment table."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.stream_manager import StreamManager
from core.video_processor import get_video_metadata, process_uploaded_video
from ui.components import format_seconds


def _build_timeline_chart(df: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["end_seconds"],
            y=df["raw_violence_score"],
            mode="lines",
            name="Raw Score",
            line=dict(color="rgba(148,163,184,0.65)", width=1.5, dash="dot"),
            hovertemplate="t=%{x:.1f}s | Raw: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["end_seconds"],
            y=df["smoothed_violence_score"],
            mode="lines+markers",
            name="Smoothed Violence Score",
            line=dict(color="#ef4444", width=2.5),
            marker=dict(
                size=7,
                color=["#ef4444" if v >= threshold else "#22c55e" for v in df["smoothed_violence_score"]],
            ),
            hovertemplate="t=%{x:.1f}s | Smoothed: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_hrect(
        y0=threshold,
        y1=1.0,
        fillcolor="rgba(239,68,68,0.10)",
        line_width=0,
        annotation_text="Alert Zone",
        annotation_position="top right",
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Threshold ({threshold:.0%})",
    )
    fig.update_layout(
        title="Violence Confidence Timeline",
        xaxis_title="Video Time (seconds)",
        yaxis_title="Violence Probability",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        hovermode="x unified",
        height=390,
        template="plotly_dark",
        legend=dict(orientation="h", y=1.12, x=0.0),
    )
    return fig


def render_upload_page(stream_manager: StreamManager) -> None:
    """Render the video upload, prediction, and timeline inspection page."""
    st.header("Video Upload & Classification")
    st.caption(
        "Upload a video clip to analyze it in forward 16-frame windows, view exact violence "
        "timestamps, and optionally export an annotated video."
    )

    if stream_manager.predictor.loaded_model.is_demo:
        st.warning("Running in **Demo Mode** — predictions are simulated from frame motion.")

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        help="For faster CPU testing, try clips between 5 and 60 seconds.",
    )

    if uploaded_file is None:
        return

    settings = stream_manager.settings
    safe_name = Path(uploaded_file.name).name  # Prevent path traversal
    input_path = settings.uploads_dir / safe_name

    # Write upload to disk only when a new file/size is selected (not on every slider drag)
    upload_sig = (safe_name, uploaded_file.size)
    if st.session_state.get("_saved_upload_sig") != upload_sig or not input_path.exists():
        input_path.write_bytes(uploaded_file.getbuffer())
        st.session_state["_saved_upload_sig"] = upload_sig

    try:
        meta = get_video_metadata(input_path)
    except Exception as exc:
        st.error(f"Could not read uploaded video: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Duration", format_seconds(meta.duration_seconds))
    m2.metric("Resolution", f"{meta.width} × {meta.height}")
    m3.metric("Source FPS", f"{meta.fps:.1f}")
    m4.metric("Total Frames", f"{meta.frame_count}")

    with st.expander("Analysis Options", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        threshold = c1.slider(
            "Violence Threshold",
            min_value=0.30,
            max_value=0.95,
            value=float(stream_manager.threshold),
            step=0.05,
        )
        stride_sec = c2.slider(
            "Clip Step (seconds)",
            min_value=0.5,
            max_value=3.0,
            value=float(settings.upload_default_stride_seconds),
            step=0.5,
            help="Lower = more frequent checks (slower). Higher = faster scan.",
        )
        smoothing = c3.slider(
            "Smoothing Window",
            min_value=1,
            max_value=7,
            value=int(stream_manager.smoothing_window),
            step=1,
        )
        save_annotated = c4.checkbox("Generate annotated MP4", value=False)
        send_sms_on_detect = st.checkbox(
            "Send SMS alert if violence is detected (respects Dry-Run & cooldown)",
            value=True,
        )

    if st.button("Run Violence Detection", type="primary"):
        progress_bar = st.progress(0.0, text="Starting video analysis...")
        annotated_path = (
            settings.uploads_dir / f"annotated_{Path(safe_name).stem}.mp4"
            if save_annotated
            else None
        )

        def _update_progress(pct: float, msg: str) -> None:
            progress_bar.progress(pct, text=msg)

        try:
            meta, predictions, segments, saved_path = process_uploaded_video(
                video_path=input_path,
                predictor=stream_manager.predictor,
                threshold=threshold,
                stride_seconds=stride_sec,
                smoothing_window=smoothing,
                output_annotated_path=annotated_path,
                progress_callback=_update_progress,
            )
        except Exception as exc:
            st.error(f"Error while analyzing video: {exc}")
            return

        if not predictions:
            st.warning("No clips could be extracted from this video.")
            return

        peak_score = max(p.smoothed_violence_score for p in predictions)
        avg_score = sum(p.smoothed_violence_score for p in predictions) / len(predictions)
        violence_clips = sum(1 for p in predictions if p.is_violence)
        overall_violence = len(segments) > 0

        # Log summary event to SQLite history
        snapshot_path = ""
        first_violent = next((p for p in predictions if p.thumbnail_bgr is not None), None)
        if first_violent is not None and first_violent.thumbnail_bgr is not None:
            snapshot_path = stream_manager.history_logger.save_snapshot(
                first_violent.thumbnail_bgr, f"upload_{Path(uploaded_file.name).stem}"
            )

        sms_status = "none"
        sms_note = ""
        if overall_violence and send_sms_on_detect:
            outcome = stream_manager.alert_service.send_violence_alert(
                camera_id=f"upload:{uploaded_file.name}",
                camera_name=f"Upload: {uploaded_file.name}",
                violence_score=peak_score,
                async_send=False,
            )
            sms_status = outcome.status
            sms_note = outcome.detail

        stream_manager.history_logger.log_event(
            camera_id=f"upload:{uploaded_file.name}",
            camera_name=f"Upload: {uploaded_file.name}",
            source_type="Upload",
            label="Violence" if overall_violence else "Non-Violence",
            violence_score=peak_score,
            confidence=peak_score if overall_violence else (1.0 - peak_score),
            latency_ms=sum(p.latency_ms for p in predictions) / len(predictions),
            is_alert=overall_violence,
            sms_status=sms_status,
            snapshot_path=snapshot_path,
            notes=sms_note or f"{len(segments)} flagged segment(s) across {len(predictions)} clips",
        )

        # Save results in session_state so downloads don't clear the view
        rows = [
            {
                "clip_index": p.clip_index,
                "start_seconds": round(p.start_seconds, 2),
                "end_seconds": round(p.end_seconds, 2),
                "time_range": f"{format_seconds(p.start_seconds)} – {format_seconds(p.end_seconds)}",
                "raw_violence_score": p.raw_violence_score,
                "smoothed_violence_score": p.smoothed_violence_score,
                "label": p.label,
                "confidence": p.confidence,
                "latency_ms": round(p.latency_ms, 1),
            }
            for p in predictions
        ]
        st.session_state["last_upload_result"] = {
            "filename": uploaded_file.name,
            "threshold": threshold,
            "overall_violence": overall_violence,
            "peak_score": peak_score,
            "avg_score": avg_score,
            "violence_clips": violence_clips,
            "total_clips": len(predictions),
            "df": pd.DataFrame(rows),
            "segments": segments,
            "sms_status": sms_status,
            "sms_note": sms_note,
            "thumbs": [
                (format_seconds(p.end_seconds), cv2.cvtColor(p.thumbnail_bgr, cv2.COLOR_BGR2RGB))
                for p in predictions
                if p.thumbnail_bgr is not None
            ][:6],
            "annotated_path": str(saved_path) if (saved_path and saved_path.exists()) else None,
        }

    result = st.session_state.get("last_upload_result")
    if result and result["filename"] == uploaded_file.name:
        st.divider()
        if result["overall_violence"]:
            st.error(
                f"**VIOLENCE DETECTED** — Peak score: **{result['peak_score']:.1%}** "
                f"across **{result['violence_clips']}/{result['total_clips']}** clips."
            )
            if result["sms_note"]:
                st.info(f"SMS Status (`{result['sms_status']}`): {result['sms_note']}")
        else:
            st.success(
                f"**NON-VIOLENCE** — No segments exceeded {result['threshold']:.0%}. "
                f"Peak score: **{result['peak_score']:.1%}**."
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak Violence Score", f"{result['peak_score']:.1%}")
        k2.metric("Average Score", f"{result['avg_score']:.1%}")
        k3.metric("Flagged Clips", f"{result['violence_clips']} / {result['total_clips']}")
        k4.metric("Incident Segments", len(result["segments"]))

        df = result["df"]
        st.plotly_chart(
            _build_timeline_chart(df, result["threshold"]),
            use_container_width=True,
        )

        if result["segments"]:
            st.subheader("Flagged Incident Segments")
            seg_rows = [
                {
                    "Segment #": s.segment_index,
                    "Start": format_seconds(s.start_seconds),
                    "End": format_seconds(s.end_seconds),
                    "Duration (s)": round(s.duration_seconds, 1),
                    "Peak Score": f"{s.peak_score:.1%}",
                    "Avg Score": f"{s.avg_score:.1%}",
                    "Clips": s.clip_count,
                }
                for s in result["segments"]
            ]
            st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)

        if result["thumbs"]:
            st.subheader("Flagged Frame Snapshots")
            t_cols = st.columns(min(3, len(result["thumbs"])))
            for i, (ts_label, img_rgb) in enumerate(result["thumbs"]):
                t_cols[i % len(t_cols)].image(img_rgb, caption=f"t = {ts_label}", use_container_width=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Clip Results (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"results_{Path(uploaded_file.name).stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if result["annotated_path"]:
            ann_bytes = Path(result["annotated_path"]).read_bytes()
            d2.download_button(
                "Download Annotated Video (MP4)",
                data=ann_bytes,
                file_name=Path(result["annotated_path"]).name,
                mime="video/mp4",
                use_container_width=True,
            )

        with st.expander("Detailed Clip Predictions Table"):
            st.dataframe(df, use_container_width=True, hide_index=True)
