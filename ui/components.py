"""Reusable UI helpers for frame overlays, placeholders, and confidence badges."""

from __future__ import annotations

import cv2
import numpy as np
import plotly.graph_objects as go


def make_placeholder_frame(title: str, subtitle: str, width: int = 640, height: int = 360) -> np.ndarray:
    """Create a clean RGB placeholder image when a camera feed is stopped or loading."""
    img = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(img, (8, 8), (width - 9, height - 9), (60, 68, 82), 2)
    cv2.putText(
        img,
        title,
        (28, height // 2 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (220, 226, 235),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        subtitle[:64],
        (28, height // 2 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (145, 158, 178),
        1,
        cv2.LINE_AA,
    )
    return img


def draw_live_overlay(
    frame_bgr: np.ndarray,
    camera_name: str,
    label: str,
    violence_score: float,
    threshold: float,
    warning_threshold: float,
    in_alert: bool,
    fps: float,
) -> np.ndarray:
    """Overlay border color, camera name, label, violence %, and FPS; return RGB image."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Pick BGR status color: red = alert/high, amber = warning, green = safe
    if in_alert or violence_score >= threshold:
        color = (45, 45, 235)
        state_text = "ALERT" if in_alert else "HIGH RISK"
    elif violence_score >= warning_threshold:
        color = (0, 165, 255)
        state_text = "WARNING"
    else:
        color = (60, 195, 80)
        state_text = "NORMAL"

    thickness = 8 if in_alert else 5
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, thickness)

    # Top dark translucent-style banner
    bar_h = min(44, max(30, h // 9))
    cv2.rectangle(out, (0, 0), (w, bar_h), (18, 20, 26), -1)

    left_text = f"{camera_name} | {state_text} ({violence_score * 100:.1f}%)"
    right_text = f"{fps:.0f} FPS"
    font_scale = max(0.45, min(0.68, w / 950.0))

    cv2.putText(
        out,
        left_text,
        (12, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        right_text,
        (max(12, w - 95), int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.9,
        (210, 215, 224),
        1,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def build_mini_sparkline(score_history: list[tuple[float, float]], threshold: float) -> go.Figure:
    """Compact Plotly line chart showing recent live violence scores for one camera."""
    fig = go.Figure()
    xs = list(range(1, len(score_history) + 1))
    ys = [s for _, s in score_history]

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color="#ef4444" if (ys and ys[-1] >= threshold) else "#3b82f6", width=2),
            fill="tozeroy",
            fillcolor="rgba(239,68,68,0.12)" if (ys and ys[-1] >= threshold) else "rgba(59,130,246,0.12)",
            hovertemplate="Clip %{x}: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ef4444", line_width=1)
    fig.update_layout(
        height=115,
        margin=dict(l=6, r=6, t=6, b=6),
        xaxis=dict(visible=False),
        yaxis=dict(range=[0, 1], tickformat=".0%", nticks=3),
        showlegend=False,
        template="plotly_dark",
    )
    return fig


def format_seconds(seconds: float) -> str:
    """Format seconds as MM:SS for readable incident timestamps."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"
