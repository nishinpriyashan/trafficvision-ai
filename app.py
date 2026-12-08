"""TRAFFICVISION AI - Main Streamlit Application."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from components.charts import render_analytics_charts
from components.dashboard import render_overview
from components.processing_view import (
    init_default_settings,
    render_live_processing,
    render_settings_page,
    render_vehicle_detection_config,
)
from components.sidebar import render_sidebar
from components.statistics import render_statistics_panel
from components.video_upload import render_video_upload
from utils.export_utils import (
    events_to_dataframe,
    export_analytics_to_json,
    export_events_to_csv,
)


st.set_page_config(
    page_title="TRAFFICVISION AI",
    page_icon=":material/traffic:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply dark navy, electric blue, and card styling across the dashboard."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #080D18;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] {
            background-color: #101827;
            border-right: 1px solid #1E293B;
        }
        .tv-hero {
            background: linear-gradient(135deg, #101827 0%, #151F30 60%, #172554 100%);
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        .tv-card {
            background-color: #151F30;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.1rem;
            transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .tv-card:hover {
            transform: translateY(-2px);
            border-color: #2563EB;
        }
        [data-testid="stMetric"] {
            background-color: #151F30;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
            font-size: 0.82rem !important;
        }
        [data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-weight: 700 !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB, #1D4ED8);
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #3B82F6, #2563EB);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_traffic_analytics_page() -> None:
    """Render the Traffic Analytics dashboard page."""
    st.markdown("## Traffic Analytics")
    result = st.session_state.get("processing_result")
    if result is None:
        st.info("No analytics available yet. Process a video in 'Live Processing' to generate real traffic statistics.")
        return

    render_statistics_panel(result.analytics_report)
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    render_analytics_charts(result.analytics_report, result.events)


def render_reports_page() -> None:
    """Render the Reports & Downloads page."""
    st.markdown("## Reports & Video Exports")
    result = st.session_state.get("processing_result")
    if result is None:
        st.info("No processed results available yet. Run 'Live Processing' to generate downloadable outputs.")
        return

    report = result.analytics_report
    events = result.events
    csv_data = export_events_to_csv(events)
    json_data = export_analytics_to_json(report)
    video_path = Path(result.output_video_path)

    st.markdown("### Download Processed Outputs")
    d1, d2, d3 = st.columns(3)

    with d1:
        if video_path.exists():
            with open(video_path, "rb") as vf:
                st.download_button(
                    label="Download Annotated MP4",
                    icon=":material/video_file:",
                    data=vf.read(),
                    file_name=video_path.name,
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True,
                )
        else:
            st.warning("Annotated MP4 file not found on disk.")

    with d2:
        st.download_button(
            label="Download Crossing Events (CSV)",
            icon=":material/table_chart:",
            data=csv_data,
            file_name=f"{video_path.stem}_crossings.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with d3:
        st.download_button(
            label="Download Analytics Report (JSON)",
            icon=":material/data_object:",
            data=json_data,
            file_name=f"{video_path.stem}_analytics.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("### Crossing Events Log")
    df = events_to_dataframe(events)
    if df.empty:
        st.info("No vehicles crossed the virtual counting line during this run.")
    else:
        st.dataframe(df, use_container_width=True)

    with st.expander("Preview JSON Analytics Report"):
        st.json(report)


def main() -> None:
    """Application entrypoint."""
    inject_custom_css()
    init_default_settings()
    selected_page = render_sidebar()

    if selected_page == "Overview":
        render_overview()
    elif selected_page == "Video Upload":
        render_video_upload()
    elif selected_page == "Vehicle Detection":
        render_vehicle_detection_config()
    elif selected_page == "Live Processing":
        render_live_processing()
    elif selected_page == "Traffic Analytics":
        render_traffic_analytics_page()
    elif selected_page == "Reports":
        render_reports_page()
    elif selected_page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
