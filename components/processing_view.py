"""Vehicle Detection configuration preview and Live Processing view."""

from __future__ import annotations

from pathlib import Path
import uuid

import cv2
import streamlit as st

from core.detector import VEHICLE_CLASSES, VehicleDetector
from core.line_crossing import CountingLineConfig
from core.video_processor import ProcessingConfig, process_video_stream
from utils.device_utils import get_device_info
from utils.video_utils import resize_frame_for_display


OUTPUT_DIR = Path("outputs")

LINE_COLOR_PRESETS: dict[str, tuple[int, int, int]] = {
    "Electric Gold": (0, 215, 255),
    "Neon Cyan": (255, 229, 0),
    "Crimson Red": (68, 68, 239),
    "Emerald Green": (94, 197, 34),
    "Electric Blue": (235, 99, 37),
}


def init_default_settings() -> None:
    """Initialize default processing settings in Streamlit session state."""
    defaults = {
        "cfg_conf": 0.35,
        "cfg_imgsz": 640,
        "cfg_categories": list(VEHICLE_CLASSES.values()),
        "cfg_line_orientation": "horizontal",
        "cfg_line_position": 0.55,
        "cfg_line_color_name": "Electric Gold",
        "cfg_enable_speed": True,
        "cfg_speed_line_position": 0.72,
        "cfg_zone_distance_m": 15.0,
        "cfg_speed_limit_kmh": 80.0,
        "cfg_show_boxes": True,
        "cfg_show_ids": True,
        "cfg_show_trails": True,
        "cfg_device": "auto",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def build_processing_config() -> ProcessingConfig:
    """Construct a `ProcessingConfig` from current Streamlit session state."""
    init_default_settings()
    color_name = st.session_state["cfg_line_color_name"]
    line_cfg = CountingLineConfig(
        orientation=st.session_state["cfg_line_orientation"],
        position_ratio=st.session_state["cfg_line_position"],
        color_bgr=LINE_COLOR_PRESETS.get(color_name, (0, 215, 255)),
        thickness=3,
        enable_speed=bool(st.session_state["cfg_enable_speed"]),
        speed_line_position_ratio=float(st.session_state["cfg_speed_line_position"]),
        zone_distance_meters=float(st.session_state["cfg_zone_distance_m"]),
        speed_limit_kmh=float(st.session_state["cfg_speed_limit_kmh"]),
    )
    return ProcessingConfig(
        conf_threshold=float(st.session_state["cfg_conf"]),
        imgsz=int(st.session_state["cfg_imgsz"]),
        enabled_categories=list(st.session_state["cfg_categories"]),
        line_config=line_cfg,
        show_boxes=bool(st.session_state["cfg_show_boxes"]),
        show_ids=bool(st.session_state["cfg_show_ids"]),
        show_trails=bool(st.session_state["cfg_show_trails"]),
        device=str(st.session_state["cfg_device"]),
    )


@st.cache_resource(show_spinner="Loading YOLO11n model...")
def get_cached_detector(device: str) -> VehicleDetector:
    """Cache the YOLO11n model across reruns to avoid unnecessary reloading."""
    return VehicleDetector(device=device)


def render_vehicle_detection_config() -> None:
    """Render the Vehicle Detection & Counting Line setup page with live frame preview."""
    init_default_settings()
    st.markdown("## Vehicle Detection & Counting Line Setup")
    st.caption("Configure YOLO11n detection parameters, active vehicle categories, and the virtual counting line.")

    col_left, col_right = st.columns([1, 1.35])

    with col_left:
        st.markdown("### Detection Parameters")
        st.session_state["cfg_conf"] = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(st.session_state["cfg_conf"]),
            step=0.05,
        )
        st.session_state["cfg_imgsz"] = st.select_slider(
            "Detection Image Size (imgsz)",
            options=[320, 480, 640, 800, 960],
            value=int(st.session_state["cfg_imgsz"]),
        )
        selected_cats = st.multiselect(
            "Enabled Vehicle Categories",
            options=list(VEHICLE_CLASSES.values()),
            default=st.session_state["cfg_categories"],
        )
        st.session_state["cfg_categories"] = selected_cats or list(VEHICLE_CLASSES.values())

        st.markdown("### Virtual Counting Line")
        st.session_state["cfg_line_orientation"] = st.radio(
            "Line Orientation",
            options=["horizontal", "vertical"],
            index=0 if st.session_state["cfg_line_orientation"] == "horizontal" else 1,
            horizontal=True,
        )
        st.session_state["cfg_line_position"] = st.slider(
            "Line Position (%)",
            min_value=10,
            max_value=90,
            value=int(round(st.session_state["cfg_line_position"] * 100)),
            step=1,
        ) / 100.0
        st.session_state["cfg_line_color_name"] = st.selectbox(
            "Line Color",
            options=list(LINE_COLOR_PRESETS.keys()),
            index=list(LINE_COLOR_PRESETS.keys()).index(st.session_state["cfg_line_color_name"]),
        )

        st.markdown("### Two-Line Speed Zone (km/h)")
        st.session_state["cfg_enable_speed"] = st.checkbox(
            "Enable Two-Line Speed Estimation",
            value=bool(st.session_state["cfg_enable_speed"]),
        )
        if st.session_state["cfg_enable_speed"]:
            st.session_state["cfg_speed_line_position"] = st.slider(
                "Speed Line 2 Position (%)",
                min_value=10,
                max_value=90,
                value=int(round(st.session_state["cfg_speed_line_position"] * 100)),
                step=1,
            ) / 100.0
            st.session_state["cfg_zone_distance_m"] = st.number_input(
                "Distance Between Line 1 & Line 2 (meters)",
                min_value=1.0,
                max_value=200.0,
                value=float(st.session_state["cfg_zone_distance_m"]),
                step=1.0,
            )
            st.session_state["cfg_speed_limit_kmh"] = st.number_input(
                "Speed Limit Alert (km/h)",
                min_value=10.0,
                max_value=250.0,
                value=float(st.session_state["cfg_speed_limit_kmh"]),
                step=5.0,
            )

    with col_right:
        st.markdown("### Counting Line Frame Preview")
        video_path = st.session_state.get("uploaded_video_path")
        if video_path and Path(video_path).exists():
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                cfg = build_processing_config()
                ratio = cfg.line_config.clamped_ratio()
                preview = frame.copy()
                color = cfg.line_config.color_bgr

                if cfg.line_config.orientation == "horizontal":
                    ly = int(round(h * ratio))
                    cv2.line(preview, (0, ly), (w, ly), color, 3, cv2.LINE_AA)
                    cv2.putText(preview, "Line 1 (A)", (16, max(28, ly - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(preview, "Line 1 (B)", (16, min(h - 14, ly + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    if cfg.line_config.enable_speed:
                        s_ratio = cfg.line_config.clamped_ratio(cfg.line_config.speed_line_position_ratio)
                        sy = int(round(h * s_ratio))
                        scol = cfg.line_config.speed_line_color_bgr
                        cv2.line(preview, (0, sy), (w, sy), scol, 2, cv2.LINE_AA)
                        cv2.putText(preview, f"Speed Line 2 ({cfg.line_config.zone_distance_meters:.1f}m)", (16, max(28, sy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, scol, 2)
                else:
                    lx = int(round(w * ratio))
                    cv2.line(preview, (lx, 0), (lx, h), color, 3, cv2.LINE_AA)
                    cv2.putText(preview, "Line 1 (A)", (max(12, lx - 110), 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(preview, "Line 1 (B)", (min(w - 110, lx + 12), 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    if cfg.line_config.enable_speed:
                        s_ratio = cfg.line_config.clamped_ratio(cfg.line_config.speed_line_position_ratio)
                        sx = int(round(w * s_ratio))
                        scol = cfg.line_config.speed_line_color_bgr
                        cv2.line(preview, (sx, 0), (sx, h), scol, 2, cv2.LINE_AA)
                        cv2.putText(preview, f"Speed Line 2 ({cfg.line_config.zone_distance_meters:.1f}m)", (min(w - 220, sx + 12), max(32, h - 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, scol, 2)

                preview_rgb = cv2.cvtColor(resize_frame_for_display(preview, 800), cv2.COLOR_BGR2RGB)
                st.image(preview_rgb, caption="First frame with configured virtual counting line", use_container_width=True)
            else:
                st.warning("Could not read preview frame from uploaded video.")
        else:
            st.info("Upload a video in 'Video Upload' to preview the counting line on your footage.")

        if st.button("Proceed to Live Processing", icon=":material/play_arrow:", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Live Processing"
            st.rerun()


def render_settings_page() -> None:
    """Render the system Settings page."""
    init_default_settings()
    st.markdown("## Settings")
    st.caption("Configure inference hardware, visualization overlays, and tracking preferences.")

    info = get_device_info()
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Compute Device")
        device_options = ["auto", "cuda", "cpu"] if info.cuda_available else ["auto", "cpu"]
        current_dev = st.session_state["cfg_device"]
        if current_dev not in device_options:
            current_dev = "auto"

        st.session_state["cfg_device"] = st.radio(
            "Processing Device",
            options=device_options,
            index=device_options.index(current_dev),
            format_func=lambda d: {
                "auto": f"Auto ({info.recommended_device.upper()})",
                "cuda": f"CUDA GPU ({info.device_name})",
                "cpu": "CPU",
            }[d],
        )
        if not info.cuda_available:
            st.warning("CUDA GPU is not available; CPU will be used for inference.")

    with c2:
        st.markdown("### Visualization Overlays")
        st.session_state["cfg_show_boxes"] = st.checkbox(
            "Show Bounding Boxes",
            value=bool(st.session_state["cfg_show_boxes"]),
        )
        st.session_state["cfg_show_ids"] = st.checkbox(
            "Show Tracking IDs & Confidence",
            value=bool(st.session_state["cfg_show_ids"]),
        )
        st.session_state["cfg_show_trails"] = st.checkbox(
            "Show Tracking Trails",
            value=bool(st.session_state["cfg_show_trails"]),
        )


def render_live_processing() -> None:
    """Render the Live Processing page with real-time YOLO11n + BoT-SORT execution."""
    init_default_settings()
    st.markdown("## Live Processing")

    video_path = st.session_state.get("uploaded_video_path")
    metadata = st.session_state.get("video_metadata")

    if not video_path or not Path(video_path).exists() or metadata is None:
        st.warning("No video loaded. Please upload a traffic video first.")
        if st.button("Go to Video Upload"):
            st.session_state["nav_page"] = "Video Upload"
            st.rerun()
        return

    config = build_processing_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 2.6])
    start_clicked = ctrl1.button("START PROCESSING", icon=":material/play_arrow:", type="primary", use_container_width=True)
    stop_clicked = ctrl2.button("STOP PROCESSING", icon=":material/stop:", use_container_width=True)
    if stop_clicked:
        st.session_state["stop_requested"] = True
        st.info("Processing stopped. Partial results (if any) are preserved safely.")

    progress_bar = st.progress(0.0)
    status_placeholder = st.empty()

    # Live KPI row
    kpi_cols = st.columns(7)
    kpi_frame = kpi_cols[0].empty()
    kpi_fps = kpi_cols[1].empty()
    kpi_active = kpi_cols[2].empty()
    kpi_total = kpi_cols[3].empty()
    kpi_ab = kpi_cols[4].empty()
    kpi_ba = kpi_cols[5].empty()
    kpi_speed = kpi_cols[6].empty()

    vid_col1, vid_col2 = st.columns(2)
    orig_placeholder = vid_col1.empty()
    proc_placeholder = vid_col2.empty()

    if start_clicked:
        st.session_state["stop_requested"] = False
        output_filename = f"processed_{Path(video_path).stem}_{uuid.uuid4().hex[:6]}.mp4"
        output_path = OUTPUT_DIR / output_filename

        try:
            detector = get_cached_detector(config.device)
            if detector.device_warning:
                st.warning(detector.device_warning)

            gen = process_video_stream(
                input_video_path=video_path,
                output_video_path=output_path,
                config=config,
                detector=detector,
                should_stop=lambda: bool(st.session_state.get("stop_requested", False)),
                yield_every_n_frames=2,
            )

            final_result = None
            try:
                while True:
                    upd = next(gen)
                    progress_bar.progress(upd.progress)
                    status_placeholder.markdown(
                        f"**Status:** Processing frame `{upd.frame_index}/{upd.total_frames}` "
                        f"({upd.progress * 100:.1f}%)"
                    )

                    kpi_frame.metric("Frame", f"{upd.frame_index}/{upd.total_frames}")
                    kpi_fps.metric("Proc. FPS", f"{upd.processing_fps:.1f}")
                    kpi_active.metric("Active Tracks", f"{upd.active_tracks}")
                    kpi_total.metric("Counted", f"{upd.counts_snapshot['total']}")
                    kpi_ab.metric("A → B", f"{upd.counts_snapshot['directions']['A_to_B']}")
                    kpi_ba.metric("B → A", f"{upd.counts_snapshot['directions']['B_to_A']}")
                    kpi_speed.metric("Avg Speed", f"{upd.counts_snapshot.get('avg_speed_kmh', 0.0):.1f} km/h")

                    orig_placeholder.image(
                        resize_frame_for_display(upd.original_frame_rgb, 720),
                        caption="Original Video",
                        use_container_width=True,
                    )
                    proc_placeholder.image(
                        resize_frame_for_display(upd.annotated_frame_rgb, 720),
                        caption="Annotated Output (YOLO11n + BoT-SORT)",
                        use_container_width=True,
                    )
            except StopIteration as stop:
                final_result = stop.value

            if final_result is not None:
                st.session_state["processing_result"] = final_result
                progress_bar.progress(1.0)
                status_placeholder.success(
                    f"Processing complete! Counted {final_result.analytics_report['total_vehicle_count']} unique vehicles "
                    f"at {final_result.analytics_report['processing_fps']} FPS."
                )
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
            return

    # Show summary if already processed in this session
    existing = st.session_state.get("processing_result")
    if existing is not None and not start_clicked:
        rep = existing.analytics_report
        progress_bar.progress(1.0)
        status_placeholder.success(
            f"Last run completed: {rep['total_vehicle_count']} unique vehicles counted "
            f"across {rep['processed_frames']} frames ({rep['processing_fps']} FPS)."
        )
        c_a, c_b, _ = st.columns([1.2, 1.2, 2])
        if c_a.button("View Traffic Analytics", icon=":material/analytics:", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Traffic Analytics"
            st.rerun()
        if c_b.button("Download Reports & Video", icon=":material/download:", use_container_width=True):
            st.session_state["nav_page"] = "Reports"
            st.rerun()
