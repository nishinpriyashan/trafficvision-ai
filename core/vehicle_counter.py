"""Vehicle counting engine combining tracked objects, virtual line crossings, and speed zone."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from core.detector import VEHICLE_CLASSES
from core.line_crossing import (
    CountingLineConfig,
    LineCrossingDetector,
    TwoLineSpeedEstimator,
)
from core.tracker import TrackedVehicle


@dataclass
class CrossingEvent:
    """Recorded event of a vehicle crossing the virtual counting line."""

    tracking_id: int
    vehicle_category: str
    confidence: float
    crossing_direction: str
    crossing_frame: int
    crossing_timestamp: float
    speed_kmh: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert crossing event to a dictionary for CSV/JSON export."""
        return asdict(self)


class VehicleCounter:
    """Tracks unique vehicle counts per category, direction, and Two-Line Speed Zone."""

    def __init__(
        self,
        line_config: CountingLineConfig,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self.line_config = line_config
        self.line_detector = LineCrossingDetector(
            config=line_config,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        self.speed_estimator: TwoLineSpeedEstimator | None = (
            TwoLineSpeedEstimator(
                config=line_config,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if line_config.enable_speed
            else None
        )
        self.category_counts: dict[str, int] = {name: 0 for name in VEHICLE_CLASSES.values()}
        self.direction_counts: dict[str, int] = {"A_to_B": 0, "B_to_A": 0}
        self.counted_unique_ids: set[int] = set()
        self.events: list[CrossingEvent] = []
        self._events_by_track: dict[int, list[CrossingEvent]] = {}

    def update(
        self,
        tracked_vehicles: list[TrackedVehicle],
        previous_centers: dict[int, tuple[float, float]],
        frame_index: int,
        fps: float,
    ) -> list[CrossingEvent]:
        """Check all currently tracked vehicles for line crossings and speed zone completion."""
        new_events: list[CrossingEvent] = []
        safe_fps = fps if fps and fps > 0 else 30.0
        timestamp = round(frame_index / safe_fps, 3)

        for vehicle in tracked_vehicles:
            prev_center = previous_centers.get(vehicle.track_id)

            # 1. Check Speed Line 2 first (if enabled)
            computed_speed: float | None = None
            if self.speed_estimator is not None:
                computed_speed = self.speed_estimator.update_line2(
                    track_id=vehicle.track_id,
                    prev_center=prev_center,
                    curr_center=vehicle.center,
                    frame_index=frame_index,
                    fps=safe_fps,
                )
                if computed_speed is not None and vehicle.track_id in self._events_by_track:
                    for ev in self._events_by_track[vehicle.track_id]:
                        if ev.speed_kmh is None:
                            ev.speed_kmh = computed_speed

            # 2. Check Primary Counting Line 1
            direction = self.line_detector.check_crossing(
                track_id=vehicle.track_id,
                prev_center=prev_center,
                curr_center=vehicle.center,
            )
            if direction is None:
                continue

            if self.speed_estimator is not None:
                line1_speed = self.speed_estimator.record_line1_crossing(
                    track_id=vehicle.track_id,
                    frame_index=frame_index,
                    fps=safe_fps,
                )
                if line1_speed is not None:
                    computed_speed = line1_speed
                else:
                    computed_speed = self.speed_estimator.vehicle_speeds_kmh.get(vehicle.track_id)

            self.direction_counts[direction] += 1

            if vehicle.track_id not in self.counted_unique_ids:
                self.counted_unique_ids.add(vehicle.track_id)
                if vehicle.category in self.category_counts:
                    self.category_counts[vehicle.category] += 1

            event = CrossingEvent(
                tracking_id=vehicle.track_id,
                vehicle_category=vehicle.category,
                confidence=round(vehicle.confidence, 4),
                crossing_direction=direction,
                crossing_frame=frame_index,
                crossing_timestamp=timestamp,
                speed_kmh=computed_speed,
            )
            self.events.append(event)
            self._events_by_track.setdefault(vehicle.track_id, []).append(event)
            new_events.append(event)

        return new_events

    def get_vehicle_speed(self, track_id: int) -> float | None:
        """Return measured speed in km/h for `track_id`, if available."""
        if self.speed_estimator is None:
            return None
        return self.speed_estimator.vehicle_speeds_kmh.get(track_id)

    @property
    def total_count(self) -> int:
        """Total unique vehicles that crossed the counting line."""
        return len(self.counted_unique_ids)

    def get_counts_snapshot(self) -> dict[str, Any]:
        """Return a snapshot of current totals and speed summary for live UI display."""
        speeds = (
            list(self.speed_estimator.vehicle_speeds_kmh.values())
            if self.speed_estimator is not None
            else []
        )
        avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else 0.0
        return {
            "total": self.total_count,
            "categories": dict(self.category_counts),
            "directions": dict(self.direction_counts),
            "total_crossings": len(self.events),
            "avg_speed_kmh": avg_speed,
            "measured_speeds_count": len(speeds),
        }
