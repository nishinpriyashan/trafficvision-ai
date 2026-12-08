"""Traffic analytics aggregation, speed statistics, and time-series computation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.detector import VEHICLE_CLASSES
from utils.video_utils import VideoMetadata


def build_analytics_report(
    events: list[dict[str, Any]],
    category_counts: dict[str, int],
    direction_counts: dict[str, int],
    total_unique_counted: int,
    unique_tracked_vehicles: int,
    processed_frames: int,
    processing_fps: float,
    video_metadata: VideoMetadata | dict[str, Any],
    vehicle_speeds_kmh: dict[int, float] | None = None,
    speed_enabled: bool = False,
    speed_limit_kmh: float = 80.0,
) -> dict[str, Any]:
    """Build a complete, JSON-serializable traffic analytics summary from real results."""
    meta_dict = (
        video_metadata.to_dict()
        if isinstance(video_metadata, VideoMetadata)
        else dict(video_metadata)
    )

    normalized_categories = {
        name: int(category_counts.get(name, 0)) for name in VEHICLE_CLASSES.values()
    }
    total_cat = sum(normalized_categories.values())
    category_percentages = {
        name: round((count / total_cat) * 100.0, 2) if total_cat > 0 else 0.0
        for name, count in normalized_categories.items()
    }

    speeds = list(vehicle_speeds_kmh.values()) if vehicle_speeds_kmh else []
    speed_stats = {
        "speed_enabled": bool(speed_enabled),
        "measured_vehicles": len(speeds),
        "avg_speed_kmh": round(sum(speeds) / len(speeds), 1) if speeds else 0.0,
        "max_speed_kmh": round(max(speeds), 1) if speeds else 0.0,
        "min_speed_kmh": round(min(speeds), 1) if speeds else 0.0,
        "speed_limit_kmh": float(speed_limit_kmh),
        "speeding_count": sum(1 for s in speeds if s > speed_limit_kmh),
    }

    return {
        "total_vehicle_count": int(total_unique_counted),
        "car_count": normalized_categories["Car"],
        "motorcycle_count": normalized_categories["Motorcycle"],
        "bus_count": normalized_categories["Bus"],
        "train_count": normalized_categories["Train"],
        "truck_count": normalized_categories["Truck"],
        "category_counts": normalized_categories,
        "category_percentages": category_percentages,
        "direction_counts": {
            "A_to_B": int(direction_counts.get("A_to_B", 0)),
            "B_to_A": int(direction_counts.get("B_to_A", 0)),
        },
        "speed_stats": speed_stats,
        "unique_tracked_vehicles": int(unique_tracked_vehicles),
        "processed_frames": int(processed_frames),
        "processing_fps": round(float(processing_fps), 2),
        "video_info": meta_dict,
        "total_crossing_events": len(events),
    }


def compute_time_series(
    events: list[dict[str, Any]],
    bucket_seconds: float = 5.0,
) -> pd.DataFrame:
    """Aggregate crossing events into time buckets for trend visualization."""
    if not events:
        return pd.DataFrame(columns=["time_bucket", "vehicle_category", "count"])

    df = pd.DataFrame(events)
    if "crossing_timestamp" not in df.columns or "vehicle_category" not in df.columns:
        return pd.DataFrame(columns=["time_bucket", "vehicle_category", "count"])

    bucket_size = max(1.0, float(bucket_seconds))
    df["time_bucket"] = (df["crossing_timestamp"] // bucket_size) * bucket_size
    grouped = (
        df.groupby(["time_bucket", "vehicle_category"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("time_bucket")
    )
    return grouped
