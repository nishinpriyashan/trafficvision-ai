"""Video upload, validation, metadata extraction, and preview component."""

from __future__ import annotations

from pathlib import Path
import uuid

import streamlit as st

from utils.video_utils import (
    SUPPORTED_VIDEO_EXTENSIONS,
    get_video_metadata,
    is_supported_video_extension,
)


TEMP_DIR = Path("temp")


def render_video_upload() -> None:
    """Render the Video Upload & Validation page."""
    st.markdown("## Video Upload")
    st.caption(
        "Upload a prerecorded traffic video (MP4, AVI, MOV, MKV). "
        "Files are validated and stored in a temporary workspace for frame-by-frame processing."
    )

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    uploaded_file = st.file_uploader(
        "Drag and drop a traffic video or browse from disk",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS)],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        if not is_supported_video_extension(uploaded_file.name):
            st.error(
                f"Unsupported file format: '{uploaded_file.name}'. "
                f"Please upload MP4, AVI, MOV, or MKV."
            )
            return

        # Save only if this is a newly uploaded file or not yet saved in this session
        current_upload_sig = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_sig") != current_upload_sig:
            suffix = Path(uploaded_file.name).suffix.lower()
            safe_stem = Path(uploaded_file.name).stem[:40].replace(" ", "_")
            dest_path = TEMP_DIR / f"{safe_stem}_{uuid.uuid4().hex[:8]}{suffix}"
            with open(dest_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                metadata = get_video_metadata(dest_path)
            except Exception as exc:
                dest_path.unlink(missing_ok=True)
                st.error(f"Invalid video file: {exc}")
                return

            st.session_state["last_upload_sig"] = current_upload_sig
            st.session_state["uploaded_video_path"] = str(dest_path)
            st.session_state["video_metadata"] = metadata
            st.session_state["processing_result"] = None
            st.success(f"Video '{uploaded_file.name}' uploaded and validated successfully.")

    metadata = st.session_state.get("video_metadata")
    video_path = st.session_state.get("uploaded_video_path")

    if metadata is None or not video_path or not Path(video_path).exists():
        st.info("No video uploaded yet. Upload a traffic video above to inspect its properties and start processing.")
        return

    st.markdown("### Video Properties")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Filename", metadata.filename)
    m2.metric("Resolution", f"{metadata.width} × {metadata.height}")
    m3.metric("Original FPS", f"{metadata.fps:.2f}")
    m4.metric("Total Frames", f"{metadata.frame_count:,}")
    m5.metric("Duration", f"{metadata.duration_sec:.2f} s")

    st.markdown("### Video Preview")
    with open(video_path, "rb") as vf:
        st.video(vf.read())

    col_a, col_b, _ = st.columns([1.2, 1.2, 2])
    with col_a:
        if st.button("Configure Detection & Line", icon=":material/tune:", use_container_width=True):
            st.session_state["nav_page"] = "Vehicle Detection"
            st.rerun()
    with col_b:
        if st.button("Go to Live Processing", icon=":material/play_arrow:", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Live Processing"
            st.rerun()
