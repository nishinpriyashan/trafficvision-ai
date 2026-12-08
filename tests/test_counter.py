"""Unit tests for VehicleCounter category and direction aggregation."""

from core.line_crossing import CountingLineConfig
from core.tracker import TrackedVehicle
from core.vehicle_counter import VehicleCounter


def _make_vehicle(track_id: int, category: str, cx: float, cy: float) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=track_id,
        class_id=2,
        category=category,
        confidence=0.91,
        bbox=(int(cx - 20), int(cy - 15), int(cx + 20), int(cy + 15)),
        center=(cx, cy),
    )


def test_vehicle_counter_categories_and_directions() -> None:
    cfg = CountingLineConfig(orientation="horizontal", position_ratio=0.5)
    counter = VehicleCounter(cfg, frame_width=1000, frame_height=600)

    # Frame 1: vehicles before line
    prev = {}
    v1 = _make_vehicle(1, "Car", 100, 280)
    v2 = _make_vehicle(2, "Truck", 300, 320)
    v3 = _make_vehicle(3, "Bus", 500, 290)
    events = counter.update([v1, v2, v3], prev, frame_index=1, fps=30.0)
    assert events == []

    # Frame 2: v1 crosses A->B, v2 crosses B->A, v3 stays above
    prev = {1: (100, 280), 2: (300, 320), 3: (500, 290)}
    v1_next = _make_vehicle(1, "Car", 100, 315)
    v2_next = _make_vehicle(2, "Truck", 300, 285)
    v3_next = _make_vehicle(3, "Bus", 500, 295)
    events = counter.update([v1_next, v2_next, v3_next], prev, frame_index=2, fps=30.0)

    assert len(events) == 2
    assert counter.total_count == 2
    assert counter.category_counts["Car"] == 1
    assert counter.category_counts["Truck"] == 1
    assert counter.category_counts["Bus"] == 0
    assert counter.direction_counts["A_to_B"] == 1
    assert counter.direction_counts["B_to_A"] == 1


def test_vehicle_counter_prevents_double_category_count() -> None:
    cfg = CountingLineConfig(orientation="horizontal", position_ratio=0.5)
    counter = VehicleCounter(cfg, frame_width=1000, frame_height=600)

    # Crosses A->B
    counter.update(
        [_make_vehicle(9, "Motorcycle", 200, 310)],
        {9: (200, 290)},
        frame_index=10,
        fps=30.0,
    )
    # Reverses B->A
    counter.update(
        [_make_vehicle(9, "Motorcycle", 200, 280)],
        {9: (200, 310)},
        frame_index=20,
        fps=30.0,
    )

    # Total unique vehicles and category count should remain 1
    assert counter.total_count == 1
    assert counter.category_counts["Motorcycle"] == 1
    assert counter.direction_counts["A_to_B"] == 1
    assert counter.direction_counts["B_to_A"] == 1
