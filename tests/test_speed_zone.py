"""Unit tests for Two-Line Speed Zone (km/h) estimation."""

from core.analytics import build_analytics_report
from core.line_crossing import CountingLineConfig
from core.tracker import TrackedVehicle
from core.vehicle_counter import VehicleCounter


def _veh(track_id: int, category: str, cx: float, cy: float) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=track_id,
        class_id=2,
        category=category,
        confidence=0.9,
        bbox=(int(cx - 20), int(cy - 15), int(cx + 20), int(cy + 15)),
        center=(cx, cy),
    )


def test_two_line_speed_both_directions() -> None:
    cfg = CountingLineConfig(
        orientation="horizontal",
        position_ratio=0.50,        # y = 500
        enable_speed=True,
        speed_line_position_ratio=0.70,  # y = 700
        zone_distance_meters=15.0,
        speed_limit_kmh=80.0,
    )
    counter = VehicleCounter(cfg, frame_width=1000, frame_height=1000)
    fps = 30.0

    # Vehicle 1 moves Line 1 -> Line 2 (15 frames = 0.5 s -> 15m / 0.5s = 30 m/s = 108.0 km/h)
    counter.update([_veh(1, "Car", 200, 510)], {1: (200, 490)}, frame_index=10, fps=fps)
    assert counter.get_vehicle_speed(1) is None
    assert counter.events[0].speed_kmh is None

    counter.update([_veh(1, "Car", 200, 710)], {1: (200, 690)}, frame_index=25, fps=fps)
    assert counter.get_vehicle_speed(1) == 108.0
    # Existing CrossingEvent should be updated retroactively
    assert counter.events[0].speed_kmh == 108.0

    # Vehicle 2 moves Line 2 -> Line 1 (30 frames = 1.0 s -> 15m / 1.0s = 15 m/s = 54.0 km/h)
    counter.update([_veh(2, "Truck", 400, 690)], {2: (400, 710)}, frame_index=40, fps=fps)
    assert counter.get_vehicle_speed(2) is None

    events = counter.update([_veh(2, "Truck", 400, 490)], {2: (400, 510)}, frame_index=70, fps=fps)
    assert len(events) == 1
    assert counter.get_vehicle_speed(2) == 54.0
    assert events[0].speed_kmh == 54.0

    report = build_analytics_report(
        events=[e.to_dict() for e in counter.events],
        category_counts=counter.category_counts,
        direction_counts=counter.direction_counts,
        total_unique_counted=counter.total_count,
        unique_tracked_vehicles=2,
        processed_frames=70,
        processing_fps=25.0,
        video_metadata={"filename": "test.mp4", "duration_sec": 2.33},
        vehicle_speeds_kmh=counter.speed_estimator.vehicle_speeds_kmh,
        speed_enabled=True,
        speed_limit_kmh=80.0,
    )
    spd = report["speed_stats"]
    assert spd["measured_vehicles"] == 2
    assert spd["avg_speed_kmh"] == 81.0
    assert spd["max_speed_kmh"] == 108.0
    assert spd["min_speed_kmh"] == 54.0
    assert spd["speeding_count"] == 1
