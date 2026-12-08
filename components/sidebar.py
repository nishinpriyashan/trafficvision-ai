"""Sidebar navigation and hardware status component."""

from __future__ import annotations

import html
import streamlit as st

from utils.device_utils import get_device_info


NAV_PAGES = [
    "Overview",
    "Video Upload",
    "Vehicle Detection",
    "Live Processing",
    "Traffic Analytics",
    "Reports",
    "Settings",
]

NAV_ICONS = {
    "Overview": ":material/dashboard:",
    "Video Upload": ":material/video_file:",
    "Vehicle Detection": ":material/center_focus_strong:",
    "Live Processing": ":material/play_circle:",
    "Traffic Analytics": ":material/analytics:",
    "Reports": ":material/description:",
    "Settings": ":material/settings:",
}


def render_sidebar() -> str:
    """Render the TrafficVision AI sidebar navigation and system status."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 1.15rem 0; border-bottom: 1px solid #1E293B;">
                <div style="display:flex; align-items:center; gap:0.7rem;">
                    <div style="width:38px; height:38px; border-radius:10px; flex-shrink:0;
                                background: linear-gradient(135deg, #2563EB, #38BDF8);
                                display:flex; align-items:center; justify-content:center;
                                box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F8FAFC" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                            <path d="M2 17l10 5 10-5"/>
                            <path d="M2 12l10 5 10-5"/>
                        </svg>
                    </div>
                    <div>
                        <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC; letter-spacing:0.05em;">
                            TRAFFICVISION AI
                        </div>
                        <div style="font-size:0.72rem; color:#94A3B8;">
                            YOLO11n + BoT-SORT
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        st.caption("NAVIGATION")

        current_page = st.session_state.get("nav_page", "Overview")
        if current_page not in NAV_PAGES:
            current_page = "Overview"

        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            index=NAV_PAGES.index(current_page),
            format_func=lambda p: f"{NAV_ICONS.get(p, '')} {p}",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        st.caption("PIPELINE SUMMARY")

        device_info = get_device_info()
        if device_info.cuda_available:
            badge_color = "#22C55E"
            badge_bg = "rgba(34, 197, 94, 0.14)"
            hw_badge = "GPU ACCELERATED"
        else:
            badge_color = "#F59E0B"
            badge_bg = "rgba(245, 158, 11, 0.14)"
            hw_badge = "CPU MODE"

        enabled_cats = st.session_state.get("cfg_categories", [])
        line_orient = str(st.session_state.get("cfg_line_orientation", "horizontal")).title()
        line_pct = int(round(float(st.session_state.get("cfg_line_position", 0.55)) * 100))
        hw_detail = f"{len(enabled_cats)} classes · {line_orient} ({line_pct}%)"

        conf_val = float(st.session_state.get("cfg_conf", 0.35))
        imgsz_val = int(st.session_state.get("cfg_imgsz", 640))
        speed_on = bool(st.session_state.get("cfg_enable_speed", True))
        zone_m = float(st.session_state.get("cfg_zone_distance_m", 15.0))
        speed_txt = f"Active ({zone_m:.0f}m)" if speed_on else "Disabled"

        video_meta = st.session_state.get("video_metadata")
        if video_meta is not None:
            video_line = f"{video_meta.width}×{video_meta.height} · {video_meta.fps:.0f} FPS"
        else:
            video_line = "No video loaded"

        result = st.session_state.get("processing_result")
        if result is not None:
            rep = result.analytics_report
            proc_status = f"Done · {rep.get('total_vehicle_count', 0)} counted"
            proc_color = "#22C55E"
        elif video_meta is not None:
            proc_status = "Ready to process"
            proc_color = "#38BDF8"
        else:
            proc_status = "Waiting for video"
            proc_color = "#94A3B8"

        st.markdown(
            f"""
            <div class="tv-card" style="padding:0.9rem; margin-top:0.25rem;">
                <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.45rem;">
                    <span style="display:inline-flex; align-items:center; gap:0.4rem;
                                 padding:0.18rem 0.55rem; border-radius:999px;
                                 background:{badge_bg}; color:{badge_color};
                                 font-size:0.68rem; font-weight:700; letter-spacing:0.05em;">
                        <span style="width:7px; height:7px; border-radius:50%; background:{badge_color}; flex-shrink:0;"></span>
                        {hw_badge}
                    </span>
                    <span style="font-size:0.72rem; color:{proc_color}; font-weight:600;">{proc_status}</span>
                </div>
                <div style="font-size:0.76rem; color:#CBD5E1; margin-bottom:0.65rem;
                            white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
                    {hw_detail}
                </div>
                <div style="border-top:1px solid #1E293B; padding-top:0.55rem;
                            display:grid; grid-template-columns:1fr 1fr; gap:0.45rem;
                            font-size:0.73rem;">
                    <div>
                        <div style="color:#64748B;">Model</div>
                        <div style="color:#F8FAFC; font-weight:600;">YOLO11n</div>
                    </div>
                    <div>
                        <div style="color:#64748B;">Tracker</div>
                        <div style="color:#F8FAFC; font-weight:600;">BoT-SORT</div>
                    </div>
                    <div>
                        <div style="color:#64748B;">Config</div>
                        <div style="color:#F8FAFC; font-weight:600;">{conf_val:.2f} · {imgsz_val}px</div>
                    </div>
                    <div>
                        <div style="color:#64748B;">Speed Zone</div>
                        <div style="color:#F8FAFC; font-weight:600;">{speed_txt}</div>
                    </div>
                </div>
                <div style="border-top:1px solid #1E293B; margin-top:0.55rem; padding-top:0.45rem;
                            font-size:0.73rem; color:#94A3B8;
                            white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
                    <strong style="color:#CBD5E1;">Source:</strong> {html.escape(video_line)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
