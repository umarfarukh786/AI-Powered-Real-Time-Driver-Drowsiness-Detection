"""AI-Powered Real-Time Driver Drowsiness Detection & Monitoring Dashboard."""

from __future__ import annotations

import html
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src.alerts import ensure_alert_wav, ensure_logo_png
from src.camera import VideoSourceError, enumerate_cameras
from src.database import DatabaseError
from src.drowsiness import DriverState
from src.face_detection import FaceModelError
from src.session_manager import MonitoringSnapshot, SessionManager

# Ensure default assets exist before page setup
ensure_alert_wav()
ensure_logo_png()

st.set_page_config(
    page_title="Driver Drowsiness Monitor",
    page_icon=str(config.LOGO_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme CSS Builder (Matte Black Sidebar + Real-World Cockpit Dark/Light Modes)
# ---------------------------------------------------------------------------
def _build_theme_css(dark_mode: bool) -> str:
    sidebar_bg = "#090b10"
    sidebar_border = "#1f2430"
    sidebar_text = "#ffffff"
    sidebar_muted = "#9ca3af"

    if dark_mode:
        app_bg = "#11141b"
        card_bg = "#181c26"
        card_sub_bg = "#1f2533"
        card_border = "#283042"
        text_primary = "#ffffff"
        text_muted = "#9ca3af"
        text_sub = "#d1d5db"
        section_color = "#f3f4f6"
        bar_track = "#262d3d"
        widget_bg = "#181c26"
        widget_border = "#333c4f"
        badge_css = """
        .badge-NORMAL { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
        .badge-WARNING { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
        .badge-DROWSY { background: rgba(249, 115, 22, 0.18); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.50); }
        .badge-CRITICAL { background: rgba(239, 68, 68, 0.20); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.55); }
        .badge-NO_FACE { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }
        .alert-warning { background: rgba(245, 158, 11, 0.14); border: 1px solid #d97706; color: #fde68a; }
        .alert-drowsy { background: rgba(249, 115, 22, 0.16); border: 1px solid #ea580c; color: #fed7aa; }
        .alert-critical { background: rgba(239, 68, 68, 0.18); border: 1px solid #dc2626; color: #fecaca; }
        .alert-info { background: #181c26; border: 1px solid #334155; color: #e2e8f0; }
        """
        mode_overrides = f"""
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
        .stApp .stMarkdown, .stApp .stCaption, .stApp [data-testid="stWidgetLabel"] p {{
            color: {text_primary};
        }}
        .stSelectbox div[data-baseweb="select"] > div,
        .stTextInput input, .stNumberInput input, .stDateInput input {{
            background-color: {widget_bg};
            color: {text_primary};
            border-color: {widget_border};
        }}
        .stButton > button {{
            background-color: {card_sub_bg};
            color: {text_primary};
            border: 1px solid {widget_border};
            border-radius: 8px;
        }}
        .stButton > button[kind="primary"] {{
            background-color: #2563eb;
            color: #ffffff;
            border: 1px solid #3b82f6;
        }}
        """
    else:
        app_bg = "#f4f6f9"
        card_bg = "#ffffff"
        card_sub_bg = "#f8fafc"
        card_border = "#e2e8f0"
        text_primary = "#0f172a"
        text_muted = "#64748b"
        text_sub = "#475569"
        section_color = "#1e293b"
        bar_track = "#e2e8f0"
        badge_css = """
        .badge-NORMAL { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
        .badge-WARNING { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
        .badge-DROWSY { background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa; }
        .badge-CRITICAL { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
        .badge-NO_FACE { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
        .alert-warning { background: #fffbeb; border: 1px solid #f59e0b; color: #92400e; }
        .alert-drowsy { background: #fff7ed; border: 1px solid #f97316; color: #9a3412; }
        .alert-critical { background: #fef2f2; border: 1px solid #ef4444; color: #991b1b; }
        .alert-info { background: #ffffff; border: 1px solid #cbd5e1; color: #334155; }
        """
        mode_overrides = f"""
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
        .stApp .stMarkdown, .stApp .stCaption, .stApp [data-testid="stWidgetLabel"] p {{
            color: {text_primary};
        }}
        .stSelectbox div[data-baseweb="select"] > div,
        .stTextInput input, .stNumberInput input, .stDateInput input {{
            background-color: #ffffff;
            color: {text_primary};
            border-color: #cbd5e1;
        }}
        .stButton > button {{
            background-color: #ffffff;
            color: {text_primary};
            border: 1px solid #cbd5e1;
            border-radius: 8px;
        }}
        .stButton > button[kind="primary"] {{
            background-color: #1e293b;
            color: #ffffff;
            border: 1px solid #1e293b;
        }}
        """

    raw_css = f"""
    <style>
        .stApp {{
            background-color: {app_bg};
            color: {text_primary};
        }}
        header[data-testid="stHeader"] {{
            background-color: {app_bg};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {sidebar_border};
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] .stCaption {{
            color: {sidebar_text} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 6px 10px;
            border-radius: 8px;
            margin-bottom: 2px;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: #161b26;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {sidebar_border};
        }}
        .sidebar-box {{
            background-color: #121620;
            border: 1px solid {sidebar_border};
            border-radius: 10px;
            padding: 10px 12px;
            margin-top: 6px;
        }}
        .sidebar-box-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {sidebar_muted};
            margin-bottom: 4px;
        }}
        .glass-card {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
        }}
        .hero-card {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-left: 5px solid var(--hero-accent, #10b981);
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 18px;
        }}
        .step-card {{
            background-color: {card_bg};
            border: 1px solid {card_border};
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 12px;
        }}
        .step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #60a5fa;
            margin-bottom: 3px;
        }}
        .step-title {{
            font-size: 0.96rem;
            font-weight: 600;
            color: {text_primary};
            margin-bottom: 3px;
        }}
        .step-desc {{
            font-size: 0.80rem;
            color: {text_sub};
        }}
        .metric-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }}
        .metric-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            font-weight: 600;
        }}
        .metric-pill {{
            font-size: 0.70rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
            background-color: {card_sub_bg};
            color: {text_sub};
            border: 1px solid {card_border};
        }}
        .metric-value {{
            font-size: 1.68rem;
            font-weight: 700;
            color: {text_primary};
            line-height: 1.2;
        }}
        .metric-sub {{
            font-size: 0.80rem;
            color: {text_sub};
            margin-top: 6px;
        }}
        .mini-bar-track {{
            width: 100%;
            height: 6px;
            background-color: {bar_track};
            border-radius: 999px;
            overflow: hidden;
            margin-top: 10px;
        }}
        .mini-bar-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }}
        .status-badge {{
            display: inline-block;
            padding: 5px 14px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.84rem;
            letter-spacing: 0.05em;
        }}
        .alert-banner {{
            padding: 12px 16px;
            border-radius: 10px;
            font-weight: 600;
            margin-bottom: 12px;
        }}
        .section-title {{
            font-size: 1.04rem;
            font-weight: 600;
            color: {section_color};
            margin: 10px 0 12px 0;
            letter-spacing: 0.01em;
        }}
        {badge_css}
        {mode_overrides}
    </style>
    """
    return "\n".join(line.strip() for line in raw_css.splitlines() if line.strip())


@st.cache_resource
def get_session_manager() -> SessionManager:
    """Persist a single SessionManager across Streamlit reruns and page switches."""
    return SessionManager()


def _init_ui_state() -> None:
    defaults: Dict[str, Any] = {
        "camera_index": config.DEFAULT_CAMERA_INDEX,
        "available_cameras": [],
        "ear_sensitivity": config.EAR_THRESHOLD_RATIO,
        "perclos_window": config.PERCLOS_WINDOW_SEC,
        "mar_threshold": config.MAR_THRESHOLD,
        "head_pitch_deg": config.HEAD_PITCH_DOWN_DEG,
        "alert_volume": config.DEFAULT_ALERT_VOLUME,
        "alert_cooldown": config.DEFAULT_ALERT_COOLDOWN_SEC,
        "muted": False,
        "draw_landmarks": True,
        "driver_name": "Default Driver",
        "uploaded_video_path": None,
        "loop_video": True,
        "dark_mode": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _html_block(markup: str) -> None:
    """Render HTML cleanly without CommonMark treating indented lines as code blocks."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _glass_card(
    label: str,
    value: str,
    sub: str = "",
    pill: str = "",
    progress_pct: Optional[float] = None,
    bar_color: str = "#3b82f6",
) -> None:
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    pill_html = f'<span class="metric-pill">{html.escape(str(pill))}</span>' if pill else ""
    sub_html = f'<div class="metric-sub">{html.escape(str(sub))}</div>' if sub else ""
    bar_html = ""
    if progress_pct is not None:
        clamped = max(0.0, min(100.0, float(progress_pct)))
        bar_html = (
            f'<div class="mini-bar-track">'
            f'<div class="mini-bar-fill" style="width:{clamped:.1f}%;background-color:{bar_color};"></div>'
            f"</div>"
        )
    _html_block(
        f"""
        <div class="glass-card">
            <div class="metric-header">
                <div class="metric-label">{safe_label}</div>
                {pill_html}
            </div>
            <div class="metric-value">{safe_value}</div>
            {bar_html}
            {sub_html}
        </div>
        """
    )


def _describe_driver_status(snap: MonitoringSnapshot) -> tuple[str, str, str]:
    """Return (headline, plain-English explanation, accent hex) for the Hero banner."""
    if not snap.running:
        return (
            "System Ready — Standby",
            "Open Live Monitoring to start your webcam or select a recorded video.",
            "#64748b",
        )
    m = snap.metrics
    if not m.face_detected or m.state == DriverState.NO_FACE:
        return (
            "Face Not Detected",
            "Center your face in front of the camera and check cabin lighting.",
            "#64748b",
        )
    if m.state == DriverState.NORMAL:
        return (
            "Driver Alert & Focused",
            "Eyes open, normal blink pattern, and upright driving posture.",
            "#10b981",
        )
    if m.state == DriverState.WARNING:
        return (
            "Early Fatigue Signs Detected",
            "Elevated blink/closure or yawning activity — stay attentive.",
            "#f59e0b",
        )
    if m.state == DriverState.DROWSY:
        return (
            "Drowsiness Detected",
            "Sustained fatigue indicators observed — consider taking a short break.",
            "#f97316",
        )
    return (
        "Critical Fatigue Alert",
        "Prolonged eye closure or nodding detected — pull over safely immediately.",
        "#ef4444",
    )


def _render_alert_banner(snap: MonitoringSnapshot) -> None:
    level = snap.alert_decision.visual_level
    if snap.last_error:
        st.error(f"System Error: {snap.last_error}")
    if snap.low_light_warning and snap.running:
        st.warning("Low-light conditions detected. Accuracy may degrade; improve cabin lighting or use IR.")
    if level in ("warning", "drowsy", "critical", "info") and snap.running:
        css_cls = f"alert-{level}"
        st.markdown(
            f'<div class="alert-banner {css_cls}">{snap.alert_decision.message}</div>',
            unsafe_allow_html=True,
        )


def _build_risk_gauge(score: float, state: DriverState) -> go.Figure:
    dark_mode = bool(st.session_state.get("dark_mode", False))
    bar_color = {
        DriverState.NORMAL: "#10b981",
        DriverState.WARNING: "#f59e0b",
        DriverState.DROWSY: "#f97316",
        DriverState.CRITICAL: "#ef4444",
        DriverState.NO_FACE: "#64748b",
    }.get(state, "#334155")

    font_color = "#f8fafc" if dark_mode else "#0f172a"
    paper_bg = "#1e293b" if dark_mode else "#ffffff"
    gauge_bg = "#0f172a" if dark_mode else "#f8fafc"
    border_col = "#334155" if dark_mode else "#cbd5e1"
    steps = (
        [
            {"range": [0, 24], "color": "rgba(16, 185, 129, 0.16)"},
            {"range": [25, 49], "color": "rgba(245, 158, 11, 0.16)"},
            {"range": [50, 74], "color": "rgba(249, 115, 22, 0.18)"},
            {"range": [75, 100], "color": "rgba(239, 68, 68, 0.22)"},
        ]
        if dark_mode
        else [
            {"range": [0, 24], "color": "#ecfdf5"},
            {"range": [25, 49], "color": "#fffbeb"},
            {"range": [50, 74], "color": "#fff7ed"},
            {"range": [75, 100], "color": "#fef2f2"},
        ]
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"color": font_color, "size": 30}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": bar_color},
                "bgcolor": gauge_bg,
                "borderwidth": 1,
                "bordercolor": border_col,
                "steps": steps,
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=18, r=18, t=22, b=10),
        paper_bgcolor=paper_bg,
        font={"color": font_color},
    )
    return fig


def _save_uploaded_video(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    tmp_dir = Path(tempfile.gettempdir()) / "drowsiness_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target = tmp_dir / f"uploaded_{uploaded_file.name}"
    target.write_bytes(uploaded_file.getbuffer())
    return target


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def _render_overview_body(manager: SessionManager) -> None:
    snap = manager.get_snapshot()
    m = snap.metrics
    headline, detail, accent_hex = _describe_driver_status(snap)

    col_head1, col_head2 = st.columns([3, 1])
    with col_head1:
        _html_block(
            f"""
            <div class="hero-card" style="--hero-accent:{accent_hex};">
                <div>
                    <div class="metric-label">Driver Safety Status</div>
                    <div style="display:flex;align-items:center;gap:10px;margin:4px 0 6px 0;flex-wrap:wrap;">
                        <span class="status-badge badge-{m.state.value}">{m.state.value}</span>
                        <span style="font-size:1.22rem;font-weight:700;">{html.escape(headline)}</span>
                    </div>
                    <div class="metric-sub">{html.escape(detail)}</div>
                    <div class="metric-sub" style="margin-top:6px;">
                        Source: <strong>{html.escape(snap.source_label)}</strong> &bull; Mode: <strong>{"LIVE" if snap.running else "STANDBY"}</strong> &bull; Elapsed: <strong>{snap.elapsed_sec:.1f}s</strong>
                    </div>
                </div>
                <div style="text-align:right;min-width:130px;">
                    <div class="metric-label">Fatigue Risk</div>
                    <div class="metric-value" style="font-size:2.1rem;">{m.risk_score:.0f}<span style="font-size:1.0rem;opacity:0.65;"> / 100</span></div>
                    <div class="metric-sub">Category: {m.state.value}</div>
                </div>
            </div>
            """
        )
    with col_head2:
        cal_text = (
            f"{snap.active_profile.baseline_ear:.3f}"
            if snap.active_profile
            else f"{manager.thresholds.ear_threshold:.3f}"
        )
        cal_pill = "Calibrated" if snap.active_profile else "Default"
        cal_sub = (
            f"{snap.active_profile.profile_name} · Thr {snap.active_profile.eye_threshold:.3f}"
            if snap.active_profile
            else "Run 5s calibration in Live Monitoring"
        )
        _glass_card("Eye Baseline (EAR)", cal_text, cal_sub, pill=cal_pill)

    _render_alert_banner(snap)

    if not snap.running:
        s1, s2, s3 = st.columns(3)
        with s1:
            _html_block(
                """
                <div class="step-card">
                    <div class="step-num">Step 1 · Select Source</div>
                    <div class="step-title">Webcam or Recorded Video</div>
                    <div class="step-desc">Go to <strong>Live Monitoring</strong> in the sidebar to choose your camera or upload a driving video.</div>
                </div>
                """
            )
        with s2:
            _html_block(
                """
                <div class="step-card">
                    <div class="step-num">Step 2 · Personalize</div>
                    <div class="step-title">5-Second Baseline Calibration</div>
                    <div class="step-desc">Look straight ahead with eyes open for 5s so thresholds adapt to your natural eye shape.</div>
                </div>
                """
            )
        with s3:
            _html_block(
                """
                <div class="step-card">
                    <div class="step-num">Step 3 · Monitor & Review</div>
                    <div class="step-title">Live Alerts & Session Reports</div>
                    <div class="step-desc">Track risk trends in <strong>Analytics</strong>, inspect logs in <strong>Event Log</strong>, and export CSV reports.</div>
                </div>
                """
            )

    ear_pct = min(100.0, (m.avg_ear / 0.40) * 100.0) if m.face_detected else 0.0
    ear_pill = ("Closed" if m.eyes_closed else "Open") if m.face_detected else "Standby"
    ear_color = "#ef4444" if m.eyes_closed else "#10b981"

    perclos_pill = "High" if m.perclos_pct >= 15.0 else ("Normal" if m.face_detected else "Standby")
    perclos_color = "#f59e0b" if m.perclos_pct >= 15.0 else "#3b82f6"

    mar_pct = min(100.0, (m.mar / 0.90) * 100.0) if m.face_detected else 0.0
    mar_pill = "Yawning" if m.yawning_now else ("Normal" if m.face_detected else "Standby")
    mar_color = "#f97316" if m.yawning_now else "#10b981"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _glass_card(
            "Eye Openness (EAR)",
            f"{m.avg_ear:.3f}",
            f"Left {m.left_ear:.3f} · Right {m.right_ear:.3f}",
            pill=ear_pill,
            progress_pct=ear_pct,
            bar_color=ear_color,
        )
    with c2:
        _glass_card(
            "Eye Closure (PERCLOS)",
            f"{m.perclos_pct:.1f}%",
            f"Safe < 15% · Window {manager.thresholds.perclos_window_sec:.0f}s",
            pill=perclos_pill,
            progress_pct=m.perclos_pct,
            bar_color=perclos_color,
        )
    with c3:
        _glass_card(
            "Mouth / Yawning (MAR)",
            f"{m.mar:.3f}",
            f"Threshold ≥ {manager.thresholds.mar_threshold:.2f}",
            pill=mar_pill,
            progress_pct=mar_pct,
            bar_color=mar_color,
        )
    with c4:
        _glass_card(
            "Blink Activity",
            f"{m.blink_rate_bpm:.0f} / min",
            f"Normal 12–20/min · Total: {m.blink_count}",
            pill="Active" if m.face_detected else "Standby",
        )

    pose_label = (
        "Nodding Down" if m.head_nodding_now else ("Aligned" if abs(m.yaw) < 20 else "Turned")
    ) if m.face_detected else "Standby"

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        _glass_card(
            "Session Yawns",
            f"{m.yawn_count}",
            "Sustained yawns detected",
            pill="Alert" if m.yawning_now else "Count",
        )
    with c6:
        _glass_card(
            "Head Posture",
            f"Pitch {m.pitch:+.1f}°",
            f"Yaw {m.yaw:+.1f}° · Roll {m.roll:+.1f}°",
            pill=pose_label,
        )
    with c7:
        _glass_card(
            "Processing Speed",
            f"{snap.fps:.1f} FPS",
            f"Landmark latency: {snap.latency_ms:.1f} ms",
            pill="Live" if snap.running else "Idle",
        )
    with c8:
        _glass_card(
            "Warnings Logged",
            f"{snap.warning_count}",
            f"Session duration: {snap.elapsed_sec:.1f} s",
            pill="SQLite",
        )

    g_col, info_col = st.columns([1.2, 1.8])
    with g_col:
        st.markdown('<div class="section-title">Live Fatigue Risk Gauge</div>', unsafe_allow_html=True)
        st.plotly_chart(_build_risk_gauge(m.risk_score, m.state), width="stretch")
    with info_col:
        st.markdown('<div class="section-title">Pipeline Health & Guidance</div>', unsafe_allow_html=True)
        _glass_card(
            "Camera & Lighting Check",
            f"Face: {'Detected' if m.face_detected else 'Not Detected'}",
            f"Cabin brightness: {snap.brightness:.0f}/255 · Detection errors: {snap.detection_errors}",
            pill="Low Light" if snap.low_light_warning else "OK",
        )
        _glass_card(
            "Risk Scoring Bands",
            "0–24 Normal · 25–49 Warning · 50–74 Drowsy · 75+ Critical",
            "Combines eye closure, PERCLOS, yawning, and head pitch with temporal smoothing.",
            pill="Rule Engine",
        )


def render_overview_page(manager: SessionManager) -> None:
    top_l, top_r = st.columns([0.8, 5.2])
    with top_l:
        if config.LOGO_PATH.exists():
            st.image(str(config.LOGO_PATH), width=76)
    with top_r:
        st.title("AI-Powered Driver Drowsiness Detection & Monitoring System")
        st.caption("Real-time EAR, PERCLOS, MAR yawning, 3D head pose, and personalized driver risk engine")

    if manager.is_running:
        @st.fragment(run_every=0.25)
        def _live_overview() -> None:
            _render_overview_body(manager)

        _live_overview()
    else:
        _render_overview_body(manager)


def _render_live_feed_body(manager: SessionManager) -> None:
    snap = manager.get_snapshot()
    m = snap.metrics

    _render_alert_banner(snap)

    if snap.calibrating:
        st.info("Calibration in progress: keep your head forward-facing and eyes naturally open.")
        st.progress(snap.calibration_progress)

    vid_col, side_col = st.columns([2.2, 1.0])
    with vid_col:
        if snap.frame_rgb is not None:
            st.image(snap.frame_rgb, channels="RGB", width="stretch", caption=f"Live Feed — {snap.source_label}")
        else:
            _html_block(
                """
                <div class="glass-card" style="height:360px;display:flex;align-items:center;justify-content:center;text-align:center;">
                    <div>
                        <div class="metric-value" style="font-size:1.3rem;">Camera Standby</div>
                        <div class="metric-sub">Select a video source and click Start Monitoring.</div>
                    </div>
                </div>
                """
            )

    with side_col:
        _glass_card(
            "Driver State",
            f"{m.state.value}",
            f"Risk Score: {m.risk_score:.1f} / 100",
        )
        eye_status = (
            f"CLOSED ({m.eye_closure_duration_sec:.1f}s)" if m.eyes_closed else "OPEN"
        ) if m.face_detected else "NO FACE"
        _glass_card("Eye Detection", eye_status, f"EAR: {m.avg_ear:.3f} | PERCLOS: {m.perclos_pct:.1f}%")

        mouth_status = (
            "YAWNING DETECTED" if m.yawning_now else "NORMAL"
        ) if m.face_detected else "NO FACE"
        _glass_card("Mouth Detection", mouth_status, f"MAR: {m.mar:.3f} | Yawns: {m.yawn_count}")

        pose_status = (
            f"NODDING ({m.head_nod_duration_sec:.1f}s)" if m.head_nodding_now else "ALIGNED"
        ) if m.face_detected else "NO FACE"
        _glass_card("Head Pose", pose_status, f"Pitch {m.pitch:+.1f}° | Yaw {m.yaw:+.1f}° | Roll {m.roll:+.1f}°")
        _glass_card("Stream Health", f"{snap.fps:.1f} FPS", f"Latency: {snap.latency_ms:.1f} ms")


def render_live_monitoring_page(manager: SessionManager) -> None:
    st.title("Live Driver Monitoring")

    src_mode = st.radio(
        "Video Source",
        options=["Live Webcam", "Recorded Video"],
        horizontal=True,
    )

    selected_source: Any = st.session_state["camera_index"]
    selected_label = f"Camera {selected_source}"
    loop_video = False

    if src_mode == "Live Webcam":
        cam_c1, cam_c2 = st.columns([2, 1])
        with cam_c1:
            cams = st.session_state["available_cameras"]
            cam_options = [c.index for c in cams] if cams else [0, 1, 2]
            idx = st.selectbox(
                "Webcam Index",
                options=cam_options,
                index=cam_options.index(st.session_state["camera_index"])
                if st.session_state["camera_index"] in cam_options
                else 0,
            )
            st.session_state["camera_index"] = idx
            selected_source = idx
            selected_label = f"Camera {idx}"
        with cam_c2:
            st.write("")
            st.write("")
            if st.button("Scan Cameras", width="stretch"):
                found = enumerate_cameras()
                st.session_state["available_cameras"] = found
                if found:
                    st.success(f"Detected {len(found)} camera(s): {[c.index for c in found]}")
                else:
                    st.warning("No working webcams detected during scan.")
    else:
        vid_c1, vid_c2 = st.columns([2, 1])
        sample_files = sorted(
            [
                p
                for p in config.SAMPLE_VIDEOS_DIR.glob("*")
                if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
            ]
        )
        with vid_c1:
            uploaded = st.file_uploader(
                "Upload a recorded driver video (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov", "mkv"],
            )
            if uploaded is not None:
                saved = _save_uploaded_video(uploaded)
                st.session_state["uploaded_video_path"] = str(saved)

            local_choice = None
            if sample_files:
                local_choice = st.selectbox(
                    "Or select local sample video from data/sample_videos/",
                    options=["(None)"] + [str(p) for p in sample_files],
                )
                if local_choice == "(None)":
                    local_choice = None

            chosen_path = local_choice or st.session_state.get("uploaded_video_path")
            selected_source = chosen_path
            selected_label = Path(chosen_path).name if chosen_path else "No video selected"
        with vid_c2:
            loop_video = st.checkbox("Loop recorded video", value=st.session_state["loop_video"])
            st.session_state["loop_video"] = loop_video

    btn_c1, btn_c2, btn_c3 = st.columns(3)
    with btn_c1:
        if st.button("Start Monitoring", type="primary", disabled=manager.is_running, width="stretch"):
            if src_mode == "Recorded Video" and not selected_source:
                st.error("Please upload or select a video file first.")
            else:
                try:
                    manager.start(
                        source=selected_source,
                        source_label=selected_label,
                        loop_video=loop_video,
                    )
                    st.rerun()
                except (VideoSourceError, FaceModelError) as exc:
                    st.error(str(exc))
    with btn_c2:
        if st.button("Stop Monitoring", disabled=not manager.is_running, width="stretch"):
            manager.stop()
            st.rerun()
    with btn_c3:
        if st.button("Calibrate Baseline (5s)", disabled=not manager.is_running, width="stretch"):
            manager.start_calibration(profile_name=st.session_state["driver_name"])

    if manager.is_running:
        @st.fragment(run_every=0.2)
        def _live_monitor_fragment() -> None:
            _render_live_feed_body(manager)

        _live_monitor_fragment()
    else:
        _render_live_feed_body(manager)


def _style_plotly(fig: go.Figure, title: str, y_title: str) -> go.Figure:
    dark_mode = bool(st.session_state.get("dark_mode", False))
    paper_bg = "#1e293b" if dark_mode else "#ffffff"
    plot_bg = "#0f172a" if dark_mode else "#f8fafc"
    font_col = "#f8fafc" if dark_mode else "#0f172a"
    grid_col = "#334155" if dark_mode else "#e2e8f0"
    fig.update_layout(
        title=title,
        xaxis_title="Elapsed Time (s)",
        yaxis_title=y_title,
        height=290,
        margin=dict(l=35, r=20, t=42, b=35),
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(color=font_col),
        xaxis=dict(gridcolor=grid_col),
        yaxis=dict(gridcolor=grid_col),
    )
    return fig


def _render_analytics_body(manager: SessionManager) -> None:
    snap = manager.get_snapshot()
    hist = snap.history

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _glass_card("Session Duration", f"{snap.elapsed_sec:.1f} s")
    with k2:
        _glass_card("Warnings Triggered", f"{snap.warning_count}")
    with k3:
        _glass_card("Blink Rate", f"{snap.metrics.blink_rate_bpm:.0f} bpm", f"Total: {snap.metrics.blink_count}")
    with k4:
        _glass_card("Yawn Count", f"{snap.metrics.yawn_count}")

    if hist:
        df = pd.DataFrame(hist)
        col_a, col_b = st.columns(2)
        with col_a:
            fig_risk = go.Figure()
            fig_risk.add_trace(
                go.Scatter(
                    x=df["elapsed_sec"],
                    y=df["risk_score"],
                    mode="lines",
                    name="Risk Score",
                    line=dict(color="#334155", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(51, 65, 85, 0.10)",
                )
            )
            st.plotly_chart(_style_plotly(fig_risk, "Risk Score Over Time", "Risk (0–100)"), width="stretch")

            fig_perclos = go.Figure()
            fig_perclos.add_trace(
                go.Scatter(
                    x=df["elapsed_sec"],
                    y=df["perclos_pct"],
                    mode="lines",
                    name="PERCLOS %",
                    line=dict(color="#d97706", width=2.5),
                )
            )
            st.plotly_chart(_style_plotly(fig_perclos, "PERCLOS Trend (%)", "PERCLOS (%)"), width="stretch")

        with col_b:
            fig_ear = go.Figure()
            fig_ear.add_trace(
                go.Scatter(
                    x=df["elapsed_sec"],
                    y=df["avg_ear"],
                    mode="lines",
                    name="Average EAR",
                    line=dict(color="#0f766e", width=2.2),
                )
            )
            fig_ear.add_hline(
                y=manager.thresholds.ear_threshold,
                line_dash="dot",
                line_color="#ef4444",
                annotation_text=f"Threshold ({manager.thresholds.ear_threshold:.3f})",
            )
            st.plotly_chart(_style_plotly(fig_ear, "Eye Aspect Ratio (EAR) Trend", "EAR"), width="stretch")

            fig_blink = go.Figure()
            fig_blink.add_trace(
                go.Scatter(
                    x=df["elapsed_sec"],
                    y=df["blink_rate_bpm"],
                    mode="lines",
                    name="Blink Rate",
                    line=dict(color="#34d399", width=2.2),
                )
            )
            st.plotly_chart(_style_plotly(fig_blink, "Blink Frequency (blinks/min)", "Blinks / min"), width="stretch")
    else:
        st.info("No live telemetry samples yet. Start monitoring on the Live Monitoring page to populate charts.")

    st.markdown('<div class="section-title">Historical Sessions Summary (SQLite)</div>', unsafe_allow_html=True)
    try:
        sessions = manager.db.get_sessions(limit=25)
        if sessions:
            sdf = pd.DataFrame(sessions).sort_values("session_id")
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Bar(x=sdf["session_id"].astype(str), y=sdf["average_risk"], name="Avg Risk", marker_color="#475569")
            )
            fig_hist.add_trace(
                go.Bar(x=sdf["session_id"].astype(str), y=sdf["maximum_risk"], name="Max Risk", marker_color="#ea580c")
            )
            dark_mode = bool(st.session_state.get("dark_mode", False))
            fig_hist.update_layout(
                barmode="group",
                title="Session Risk Comparison",
                xaxis_title="Session ID",
                yaxis_title="Risk Score",
                height=270,
                paper_bgcolor="#1e293b" if dark_mode else "#ffffff",
                plot_bgcolor="#0f172a" if dark_mode else "#f8fafc",
                font=dict(color="#f8fafc" if dark_mode else "#0f172a"),
                xaxis=dict(gridcolor="#334155" if dark_mode else "#e2e8f0"),
                yaxis=dict(gridcolor="#334155" if dark_mode else "#e2e8f0"),
            )
            st.plotly_chart(fig_hist, width="stretch")
        else:
            st.caption("No completed sessions stored in SQLite yet.")
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")


def render_analytics_page(manager: SessionManager) -> None:
    st.title("Drowsiness Analytics")
    if manager.is_running:
        @st.fragment(run_every=0.5)
        def _live_analytics() -> None:
            _render_analytics_body(manager)

        _live_analytics()
    else:
        _render_analytics_body(manager)


def render_event_log_page(manager: SessionManager) -> None:
    st.title("Drowsiness Event Log")

    try:
        event_types = ["ALL"] + manager.db.get_distinct_event_types()
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    f1, f2, f3 = st.columns([1.4, 1.2, 1.0])
    with f1:
        selected_type = st.selectbox("Filter by Event Type", options=event_types)
    with f2:
        filter_by_date = st.checkbox("Filter by Date", value=False)
        selected_date = st.date_input("Date", value=date.today(), disabled=not filter_by_date)
    with f3:
        max_rows = st.number_input("Max Rows", min_value=25, max_value=2000, value=250, step=25)

    date_prefix = selected_date.isoformat() if filter_by_date else None
    try:
        events = manager.db.get_events(
            event_type=selected_type,
            date_prefix=date_prefix,
            limit=int(max_rows),
        )
    except DatabaseError as exc:
        st.error(f"Failed retrieving events: {exc}")
        return

    if not events:
        st.info("No matching drowsiness events found in SQLite.")
        return

    df = pd.DataFrame(events)[["event_id", "timestamp", "event_type", "risk_score", "severity", "session_id"]]
    st.dataframe(df, width="stretch", hide_index=True)

    csv_data = manager.db.export_events_csv(events)
    st.download_button(
        label="Export Filtered Events (CSV)",
        data=csv_data,
        file_name=f"drowsiness_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def render_settings_page(manager: SessionManager) -> None:
    st.title("System Settings & Calibration")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Detection & Camera Settings</div>', unsafe_allow_html=True)
        cam_idx = st.number_input(
            "Default Camera Index",
            min_value=0,
            max_value=10,
            value=int(st.session_state["camera_index"]),
            step=1,
        )
        st.session_state["camera_index"] = int(cam_idx)

        draw_lm = st.checkbox("Render Facial Landmark Overlay", value=st.session_state["draw_landmarks"])
        st.session_state["draw_landmarks"] = draw_lm

        ear_ratio = st.slider(
            "Eye Closure Sensitivity (Threshold / Baseline EAR)",
            min_value=0.60,
            max_value=0.88,
            value=float(st.session_state["ear_sensitivity"]),
            step=0.01,
            help="Higher ratio detects eye closure sooner; lower ratio reduces false positives.",
        )
        st.session_state["ear_sensitivity"] = ear_ratio

        perclos_win = st.slider(
            "PERCLOS Observation Window (seconds)",
            min_value=15.0,
            max_value=120.0,
            value=float(st.session_state["perclos_window"]),
            step=5.0,
        )
        st.session_state["perclos_window"] = perclos_win

        mar_thr = st.slider(
            "Yawning Sensitivity (MAR Threshold)",
            min_value=0.45,
            max_value=0.85,
            value=float(st.session_state["mar_threshold"]),
            step=0.02,
        )
        st.session_state["mar_threshold"] = mar_thr

        pitch_deg = st.slider(
            "Head Nodding Pitch Threshold (degrees)",
            min_value=8.0,
            max_value=30.0,
            value=float(st.session_state["head_pitch_deg"]),
            step=1.0,
        )
        st.session_state["head_pitch_deg"] = pitch_deg

    with col2:
        st.markdown('<div class="section-title">Alert & Audio Settings</div>', unsafe_allow_html=True)
        volume = st.slider(
            "Alert Volume",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["alert_volume"]),
            step=0.05,
        )
        st.session_state["alert_volume"] = volume

        cooldown = st.slider(
            "Alert Cooldown (seconds)",
            min_value=1.0,
            max_value=20.0,
            value=float(st.session_state["alert_cooldown"]),
            step=0.5,
        )
        st.session_state["alert_cooldown"] = cooldown

        muted = st.checkbox("Mute Audio Alerts", value=bool(st.session_state["muted"]))
        st.session_state["muted"] = muted

        manager.update_settings(
            ear_sensitivity_ratio=ear_ratio,
            perclos_window_sec=perclos_win,
            mar_threshold=mar_thr,
            head_pitch_down_deg=pitch_deg,
            alert_volume=volume,
            alert_cooldown_sec=cooldown,
            muted=muted,
            draw_landmarks=draw_lm,
        )

        if st.button("Test Alert Sound", width="stretch"):
            if manager.alert_manager.test_sound():
                st.success("Alert sound played.")
            else:
                st.warning("Audio device unavailable; visual alerts remain active.")

        st.markdown('<div class="section-title">Driver-Specific Calibration</div>', unsafe_allow_html=True)
        driver_name = st.text_input("Driver Profile Name", value=st.session_state["driver_name"])
        st.session_state["driver_name"] = driver_name

        if st.button("Calibrate / Recalibrate Active Driver (5s)", disabled=not manager.is_running, width="stretch"):
            manager.start_calibration(profile_name=driver_name)
            st.info("Calibration started — look straight ahead with eyes open for 5 seconds.")
        if not manager.is_running:
            st.caption("Start live monitoring first to capture supervised calibration frames.")

        try:
            profiles = manager.db.get_calibration_profiles()
            if profiles:
                labels = [
                    f"#{p['profile_id']} {p['profile_name']} (EAR {p['baseline_ear']:.3f} -> thr {p['eye_threshold']:.3f})"
                    for p in profiles
                ]
                chosen_label = st.selectbox("Saved Driver Profiles", options=labels)
                chosen_profile = profiles[labels.index(chosen_label)]
                if st.button("Load Selected Profile"):
                    manager.select_profile(chosen_profile)
                    st.success(f"Loaded profile '{chosen_profile['profile_name']}'.")
        except DatabaseError as exc:
            st.error(f"Could not read calibration profiles: {exc}")

    st.divider()
    st.markdown('<div class="section-title">Database & Privacy Controls</div>', unsafe_allow_html=True)
    st.caption(
        f"SQLite Path: `{config.DB_PATH}` — Privacy mode active: only numeric event metadata "
        "and session statistics are stored (no raw face images or video frames are saved)."
    )
    if st.button("Clear Monitoring Session & Event History"):
        try:
            manager.db.clear_monitoring_history()
            st.success("Cleared session and event history from SQLite.")
        except DatabaseError as exc:
            st.error(f"Database clear failed: {exc}")


def render_session_report_page(manager: SessionManager) -> None:
    st.title("Session Report & Export")

    try:
        sessions = manager.db.get_sessions(limit=100)
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    if not sessions:
        st.info("No monitoring sessions recorded yet. Start and stop a session to generate a report.")
        return

    options = [
        f"Session #{s['session_id']} — {s['start_time']} (Duration: {s['duration']:.1f}s)"
        for s in sessions
    ]
    selected_idx = st.selectbox("Select Session", options=range(len(options)), format_func=lambda i: options[i])
    session = sessions[selected_idx]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _glass_card("Start Time (UTC)", str(session["start_time"]))
    with c2:
        _glass_card("End Time (UTC)", str(session["end_time"] or "In Progress"))
    with c3:
        _glass_card("Total Duration", f"{float(session['duration']):.1f} s")
    with c4:
        _glass_card("Drowsiness Warnings", f"{int(session['total_alerts'])}")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        _glass_card("Total Blinks", f"{int(session.get('total_blinks', 0))}")
    with c6:
        _glass_card("Total Yawns", f"{int(session.get('total_yawns', 0))}")
    with c7:
        _glass_card("Highest Risk Score", f"{float(session['maximum_risk']):.1f} / 100")
    with c8:
        _glass_card("Average Risk Score", f"{float(session['average_risk']):.1f} / 100")

    try:
        csv_report = manager.db.export_session_report_csv(int(session["session_id"]))
        st.download_button(
            label=f"Export Session #{session['session_id']} Report (CSV)",
            data=csv_report,
            file_name=f"session_{session['session_id']}_report.csv",
            mime="text/csv",
            type="primary",
        )
    except DatabaseError as exc:
        st.error(f"Export failed: {exc}")


# ---------------------------------------------------------------------------
# Sidebar Navigation & Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    _init_ui_state()
    manager = get_session_manager()

    with st.sidebar:
        brand_col1, brand_col2 = st.columns([1, 3])
        with brand_col1:
            if config.LOGO_PATH.exists():
                st.image(str(config.LOGO_PATH), width=48)
        with brand_col2:
            st.markdown("### DriveSafe AI")
            st.caption("Fatigue Monitor")

        status_dot = "🟢" if manager.is_running else "⚪"
        status_label = "MONITORING ACTIVE" if manager.is_running else "STANDBY"
        st.markdown(
            f'<div class="sidebar-box"><div class="sidebar-box-label">System Status</div>'
            f'<strong>{status_dot} {status_label}</strong></div>',
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Live Monitoring",
                "Analytics",
                "Event Log",
                "Settings",
                "Session Report",
            ],
        )

        st.divider()
        theme_choice = st.radio(
            "Dashboard Theme",
            options=["Dark Mode", "Light Mode"],
            index=0 if st.session_state.get("dark_mode", True) else 1,
            horizontal=True,
        )
        st.session_state["dark_mode"] = theme_choice == "Dark Mode"

        snap = manager.get_snapshot()
        _html_block(
            f"""
            <div class="sidebar-box">
                <div class="sidebar-box-label">Live Telemetry</div>
                <div style="font-size:0.86rem;line-height:1.55;">
                    State: <strong>{snap.metrics.state.value}</strong><br/>
                    Risk Score: <strong>{snap.metrics.risk_score:.1f} / 100</strong><br/>
                    Stream: <strong>{snap.fps:.1f} FPS</strong>
                </div>
            </div>
            """
        )

    st.markdown(_build_theme_css(bool(st.session_state.get("dark_mode", True))), unsafe_allow_html=True)

    if page == "Overview":
        render_overview_page(manager)
    elif page == "Live Monitoring":
        render_live_monitoring_page(manager)
    elif page == "Analytics":
        render_analytics_page(manager)
    elif page == "Event Log":
        render_event_log_page(manager)
    elif page == "Settings":
        render_settings_page(manager)
    elif page == "Session Report":
        render_session_report_page(manager)


if __name__ == "__main__":
    main()
