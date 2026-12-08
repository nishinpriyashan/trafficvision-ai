"""Interactive Plotly charts for TrafficVision AI analytics."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.analytics import compute_time_series
from core.detector import CATEGORY_COLORS_HEX


def _apply_dark_layout(fig: go.Figure, title: str) -> go.Figure:
    """Apply consistent dark navy styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=15)),
        paper_bgcolor="rgba(21, 31, 48, 0.85)",
        plot_bgcolor="rgba(16, 24, 39, 0.5)",
        font=dict(color="#CBD5E1", size=12),
        margin=dict(l=24, r=24, t=48, b=24),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1"),
        ),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    return fig


def render_analytics_charts(report: dict[str, Any], events: list[dict[str, Any]]) -> None:
    """Render the 4 interactive Plotly charts for traffic analytics."""
    cats = report.get("category_counts", {})
    dirs = report.get("direction_counts", {})

    cat_names = list(cats.keys())
    cat_values = [cats[k] for k in cat_names]
    cat_colors = [CATEGORY_COLORS_HEX.get(k, "#2563EB") for k in cat_names]

    col1, col2 = st.columns(2)

    # 1. Vehicle Category Distribution Pie Chart
    with col1:
        if sum(cat_values) > 0:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=cat_names,
                        values=cat_values,
                        hole=0.48,
                        marker=dict(colors=cat_colors),
                        textinfo="label+percent",
                    )
                ]
            )
        else:
            fig_pie = go.Figure()
            fig_pie.add_annotation(
                text="No vehicle crossings recorded",
                showarrow=False,
                font=dict(color="#94A3B8", size=14),
            )
        st.plotly_chart(_apply_dark_layout(fig_pie, "Vehicle Category Distribution"), use_container_width=True)

    # 2. Vehicle Count by Category Bar Chart
    with col2:
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=cat_names,
                    y=cat_values,
                    marker_color=cat_colors,
                    text=cat_values,
                    textposition="auto",
                )
            ]
        )
        fig_bar.update_yaxes(title_text="Count")
        st.plotly_chart(_apply_dark_layout(fig_bar, "Vehicle Count by Category"), use_container_width=True)

    col3, col4 = st.columns(2)

    # 3. Direction Comparison Chart
    with col3:
        dir_labels = ["Direction A → B", "Direction B → A"]
        dir_vals = [dirs.get("A_to_B", 0), dirs.get("B_to_A", 0)]
        fig_dir = go.Figure(
            data=[
                go.Bar(
                    x=dir_labels,
                    y=dir_vals,
                    marker_color=["#2563EB", "#22C55E"],
                    text=dir_vals,
                    textposition="auto",
                )
            ]
        )
        fig_dir.update_yaxes(title_text="Vehicles")
        st.plotly_chart(_apply_dark_layout(fig_dir, "Direction Comparison"), use_container_width=True)

    # 4. Vehicle Count Over Time Chart
    with col4:
        ts_df = compute_time_series(events, bucket_seconds=5.0)
        if not ts_df.empty:
            fig_ts = px.bar(
                ts_df,
                x="time_bucket",
                y="count",
                color="vehicle_category",
                color_discrete_map=CATEGORY_COLORS_HEX,
                barmode="stack",
                labels={
                    "time_bucket": "Video Timestamp (s)",
                    "count": "Crossings",
                    "vehicle_category": "Category",
                },
            )
        else:
            fig_ts = go.Figure()
            fig_ts.add_annotation(
                text="No timestamped crossing events yet",
                showarrow=False,
                font=dict(color="#94A3B8", size=14),
            )
        st.plotly_chart(_apply_dark_layout(fig_ts, "Vehicle Count Over Time"), use_container_width=True)

    # 5. Speed Distribution Chart (when speed measurements exist)
    speed_values = [
        ev["speed_kmh"]
        for ev in events
        if ev.get("speed_kmh") is not None
    ]
    if speed_values:
        fig_spd = go.Figure(
            data=[
                go.Histogram(
                    x=speed_values,
                    nbinsx=12,
                    marker_color="#2563EB",
                    opacity=0.9,
                )
            ]
        )
        limit = report.get("speed_stats", {}).get("speed_limit_kmh")
        if limit:
            fig_spd.add_vline(
                x=limit,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Limit: {limit:.0f} km/h",
                annotation_font_color="#EF4444",
            )
        fig_spd.update_xaxes(title_text="Speed (km/h)")
        fig_spd.update_yaxes(title_text="Vehicles")
        st.plotly_chart(
            _apply_dark_layout(fig_spd, "Vehicle Speed Distribution (km/h)"),
            use_container_width=True,
        )
