"""CSV and JSON export utilities for TrafficVision AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


CSV_COLUMNS = [
    "tracking_id",
    "vehicle_category",
    "confidence",
    "crossing_direction",
    "crossing_frame",
    "crossing_timestamp",
    "speed_kmh",
]


def events_to_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert crossing event dictionaries into a structured DataFrame."""
    if not events:
        return pd.DataFrame(columns=CSV_COLUMNS)

    df = pd.DataFrame(events)
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[CSV_COLUMNS]


def export_events_to_csv(
    events: list[dict[str, Any]],
    output_path: str | Path | None = None,
) -> str:
    """Serialize vehicle crossing events to CSV string and optionally write to disk."""
    df = events_to_dataframe(events)
    csv_content = df.to_csv(index=False)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(csv_content, encoding="utf-8")

    return csv_content


def export_analytics_to_json(
    analytics_report: dict[str, Any],
    output_path: str | Path | None = None,
) -> str:
    """Serialize analytics report dictionary to formatted JSON and optionally write to disk."""
    json_content = json.dumps(analytics_report, indent=2, default=str)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json_content, encoding="utf-8")

    return json_content
