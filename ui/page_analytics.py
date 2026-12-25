"""Detection History & Analytics page powered by SQLite, Pandas, and Plotly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core.stream_manager import StreamManager


def render_analytics_page(stream_manager: StreamManager) -> None:
    """Render persistent detection analytics, charts, alert snapshots, and CSV export."""
    st.header("Detection History & Analytics")
    st.caption("Explore saved detections and alerts with Pandas aggregations and interactive Plotly charts.")

    logger = stream_manager.history_logger
    metrics = logger.get_summary_metrics()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Logged Events", metrics["total_events"])
    k2.metric("Confirmed Alerts", metrics["total_alerts"])
    k3.metric("SMS Sent / Simulated", metrics["total_sms"])
    k4.metric("Avg Violence Score", f"{metrics['avg_score']:.1%}")

    # Always show the real RWF-2000 model evaluation plot so reviewers/interviewers can inspect it
    eval_plot = stream_manager.settings.eval_plot_path
    with st.expander("Fine-Tuned Model Performance (RWF-2000 Test Split — 400 Videos)"):
        if eval_plot.exists():
            st.image(str(eval_plot), use_container_width=True)
            st.markdown(
                "- **Accuracy:** 76.0% (121 TN, 79 FP, 17 FN, 183 TP)  \n"
                "- **Violence Recall:** **91.5%** (catches 183 / 200 fights — only 17 missed)  \n"
                "- **Violence Precision:** **69.8%** (79 false alarms — mitigated using smoothing & K-clip confirmation)  \n"
                "- **Violence F1 Score:** **79.2%** (best checkpoint selected at Epoch 1)"
            )
        else:
            st.info("No `evaluation_results.png` found inside the model directory.")

    st.divider()

    # Filters
    f1, f2, f3, f4 = st.columns([2, 1.5, 1, 1])
    camera_options = ["All"] + logger.get_distinct_cameras()
    selected_cam = f1.selectbox("Camera / Source", camera_options)
    selected_type = f2.selectbox(
        "Source Type",
        ["All", "Upload", "Live (webcam)", "Live (rtsp)", "Live (video_file)"],
    )
    only_alerts = f3.checkbox("Alerts only", value=False)
    row_limit = f4.number_input("Max rows", min_value=50, max_value=5000, value=500, step=50)

    df = logger.load_history_df(
        limit=int(row_limit),
        camera_name=selected_cam,
        only_alerts=only_alerts,
        source_type=selected_type,
    )

    if df.empty:
        st.info(
            "No detection events match your current filters yet. "
            "Run **Video Upload** or **Live Monitor** to generate real detection history."
        )
        return

    # Charts row 1
    c1, c2 = st.columns(2)
    with c1:
        time_df = df.sort_values("timestamp").copy()
        fig_time = px.scatter(
            time_df,
            x="timestamp",
            y="violence_score",
            color="label",
            symbol="is_alert",
            hover_data=["camera_name", "source_type", "sms_status"],
            color_discrete_map={"Violence": "#ef4444", "Non-Violence": "#22c55e"},
            title="Detections Over Time",
            template="plotly_dark",
        )
        fig_time.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), height=330)
        st.plotly_chart(fig_time, use_container_width=True)

    with c2:
        cam_counts = (
            df.groupby(["camera_name", "label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        fig_cam = px.bar(
            cam_counts,
            x="camera_name",
            y="count",
            color="label",
            barmode="group",
            color_discrete_map={"Violence": "#ef4444", "Non-Violence": "#22c55e"},
            title="Events by Camera / Source",
            template="plotly_dark",
        )
        fig_cam.update_layout(height=330)
        st.plotly_chart(fig_cam, use_container_width=True)

    # Charts row 2
    c3, c4 = st.columns(2)
    with c3:
        fig_hist = px.histogram(
            df,
            x="violence_score",
            nbins=20,
            color="label",
            color_discrete_map={"Violence": "#ef4444", "Non-Violence": "#22c55e"},
            title="Violence Score Distribution",
            template="plotly_dark",
        )
        fig_hist.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), height=310)
        st.plotly_chart(fig_hist, use_container_width=True)

    with c4:
        ratio = df["label"].value_counts().reset_index()
        ratio.columns = ["label", "count"]
        fig_pie = px.pie(
            ratio,
            names="label",
            values="count",
            hole=0.45,
            color="label",
            color_discrete_map={"Violence": "#ef4444", "Non-Violence": "#22c55e"},
            title="Violence vs. Non-Violence Breakdown",
            template="plotly_dark",
        )
        fig_pie.update_layout(height=310)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Recent alert snapshots
    snap_df = df[(df["is_alert"]) & (df["snapshot_path"].fillna("") != "")].head(6)
    if not snap_df.empty:
        st.subheader("Recent Alert Snapshots")
        cols = st.columns(min(3, len(snap_df)))
        for idx, (_, row) in enumerate(snap_df.iterrows()):
            snap_file = Path(str(row["snapshot_path"]))
            if snap_file.exists():
                caption = (
                    f"{row['camera_name']} · {row['violence_score']:.1%} · "
                    f"{pd.to_datetime(row['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}"
                )
                cols[idx % len(cols)].image(str(snap_file), caption=caption, use_container_width=True)

    st.subheader("Event History Table")
    display_cols = [
        "timestamp",
        "camera_name",
        "source_type",
        "label",
        "violence_score",
        "confidence",
        "latency_ms",
        "is_alert",
        "sms_status",
        "notes",
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    a1, a2 = st.columns([2, 1])
    a1.download_button(
        "Export Filtered History to CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="violence_detection_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
    with a2:
        with st.expander("Danger Zone: Clear History"):
            confirm_clear = st.checkbox(
                "I confirm deleting all events & alert snapshots",
                key="confirm_clear_history",
            )
            admin_ok = True
            if stream_manager.settings.is_admin_protected:
                entered_pw = st.text_input("Admin Password", type="password", key="clear_admin_pw")
                admin_ok = entered_pw == stream_manager.settings.admin_password
            if st.button(
                "Clear All History",
                disabled=not (confirm_clear and admin_ok),
                use_container_width=True,
            ):
                rows_del, snaps_del = logger.clear_history(delete_snapshots=True)
                st.success(f"Cleared {rows_del} event(s) and {snaps_del} snapshot(s).")
                st.rerun()
