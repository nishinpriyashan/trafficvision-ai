"""Overview landing dashboard component."""

from __future__ import annotations

import streamlit as st

from utils.device_utils import get_device_info


def render_overview() -> None:
    """Render the TrafficVision AI overview page."""
    st.markdown(
        """
        <div class="tv-hero">
            <div style="font-size:0.8rem; font-weight:600; color:#38BDF8; letter-spacing:0.08em; text-transform:uppercase;">
                Computer Vision Traffic Intelligence
            </div>
            <h1 style="margin:0.3rem 0 0.5rem 0; font-size:2.1rem; color:#F8FAFC;">
                TRAFFICVISION AI
            </h1>
            <p style="margin:0; font-size:1.02rem; color:#CBD5E1; max-width:760px;">
                Intelligent Vehicle Detection, Tracking &amp; Traffic Analytics powered by
                <strong>YOLO11n</strong>, <strong>BoT-SORT</strong>, and <strong>OpenCV</strong>.
                Upload prerecorded traffic footage to detect vehicles, assign persistent IDs,
                count bidirectional line crossings, and export annotated MP4, CSV, and JSON reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### End-to-End Processing Pipeline")
    steps = [
        ("1. Upload Traffic Video", "MP4, AVI, MOV, MKV with automatic metadata & codec validation", "#2563EB"),
        ("2. YOLO11n Detection", "Detect Cars, Motorcycles, Buses & Trucks in every frame", "#2563EB"),
        ("3. BoT-SORT Tracking", "Assign persistent unique tracking IDs & trajectory trails", "#2563EB"),
        ("4. Virtual Counting Line", "Bidirectional A->B & B->A crossing logic without duplicates", "#2563EB"),
        ("5. Analytics & Exports", "Interactive Plotly charts + annotated MP4, CSV & JSON reports", "#22C55E"),
    ]
    cols = st.columns(5)
    for col, (title, desc, accent) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="tv-card" style="min-height:145px; border-top:3px solid {accent};">
                    <div style="font-weight:700; font-size:0.92rem; color:#F8FAFC; margin-bottom:0.45rem;">
                        {title}
                    </div>
                    <div style="font-size:0.8rem; color:#94A3B8; line-height:1.45;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("### Supported Vehicle Categories")
        cat_cols = st.columns(5)
        categories = [
            ("Car", "COCO ID 2", "#3B82F6"),
            ("Motorcycle", "COCO ID 3", "#22C55E"),
            ("Bus", "COCO ID 5", "#F59E0B"),
            ("Train", "COCO ID 6", "#06B6D4"),
            ("Truck", "COCO ID 7", "#A855F7"),
        ]
        for cc, (name, cid, color) in zip(cat_cols, categories):
            with cc:
                st.markdown(
                    f"""
                    <div class="tv-card" style="text-align:center; padding:0.9rem;">
                        <div style="width:12px; height:12px; border-radius:50%; background:{color}; margin:0 auto 0.45rem auto;"></div>
                        <div style="font-weight:600; color:#F8FAFC; font-size:0.92rem;">{name}</div>
                        <div style="font-size:0.75rem; color:#94A3B8;">{cid}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with c2:
        st.markdown("### Compute Environment")
        info = get_device_info()
        st.markdown(
            f"""
            <div class="tv-card" style="padding:1rem;">
                <div style="font-size:0.86rem; color:#CBD5E1; line-height:1.7;">
                    <div><strong>Accelerator:</strong> {info.device_name}</div>
                    <div><strong>CUDA Available:</strong> {"Yes" if info.cuda_available else "No"}</div>
                    <div><strong>VRAM:</strong> {f"{info.vram_gb} GB" if info.vram_gb else "N/A"}</div>
                    <div><strong>PyTorch:</strong> {info.torch_version}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    if st.button("Get Started: Upload a Traffic Video", icon=":material/arrow_forward:", type="primary"):
        st.session_state["nav_page"] = "Video Upload"
        st.rerun()
