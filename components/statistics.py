"""KPI statistics display component."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_statistics_panel(report: dict[str, Any]) -> None:
    """Render Total Vehicles, Vehicle Breakdown, Direction Analysis, and Additional Stats."""
    total = report.get("total_vehicle_count", 0)
    cats = report.get("category_counts", {})
    pcts = report.get("category_percentages", {})
    dirs = report.get("direction_counts", {})
    video_info = report.get("video_info", {})

    st.markdown("### Total Vehicles & Direction Analysis")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Unique Vehicles", f"{total:,}")
    k2.metric("Direction A → B", f"{dirs.get('A_to_B', 0):,}")
    k3.metric("Direction B → A", f"{dirs.get('B_to_A', 0):,}")
    k4.metric("Unique Tracked IDs", f"{report.get('unique_tracked_vehicles', 0):,}")

    st.markdown("### Vehicle Category Breakdown")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cars", f"{cats.get('Car', 0):,}", f"{pcts.get('Car', 0.0):.1f}%")
    c2.metric("Motorcycles", f"{cats.get('Motorcycle', 0):,}", f"{pcts.get('Motorcycle', 0.0):.1f}%")
    c3.metric("Buses", f"{cats.get('Bus', 0):,}", f"{pcts.get('Bus', 0.0):.1f}%")
    c4.metric("Trains", f"{cats.get('Train', 0):,}", f"{pcts.get('Train', 0.0):.1f}%")
    c5.metric("Trucks", f"{cats.get('Truck', 0):,}", f"{pcts.get('Truck', 0.0):.1f}%")

    st.markdown("### Processing & Video Statistics")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Processed Frames", f"{report.get('processed_frames', 0):,}")
    s2.metric("Video Duration", f"{video_info.get('duration_sec', 0.0):.2f} s")
    s3.metric("Average Processing FPS", f"{report.get('processing_fps', 0.0):.2f}")
    s4.metric("Total Crossing Events", f"{report.get('total_crossing_events', 0):,}")

    speed_stats = report.get("speed_stats", {})
    if speed_stats.get("speed_enabled"):
        st.markdown("### Speed Zone Analysis (km/h)")
        sp1, sp2, sp3, sp4 = st.columns(4)
        sp1.metric("Average Speed", f"{speed_stats.get('avg_speed_kmh', 0.0):.1f} km/h")
        sp2.metric("Max Speed", f"{speed_stats.get('max_speed_kmh', 0.0):.1f} km/h")
        sp3.metric("Measured Vehicles", f"{speed_stats.get('measured_vehicles', 0):,}")
        sp4.metric(
            f"Over Limit ({speed_stats.get('speed_limit_kmh', 80):.0f} km/h)",
            f"{speed_stats.get('speeding_count', 0):,}",
        )
