"""BoT-SORT multi-object tracking state and trajectory history manager."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from core.detector import VEHICLE_CLASSES


@dataclass(frozen=True)
class TrackedVehicle:
    """Single tracked vehicle detection in a video frame."""

    track_id: int
    class_id: int
    category: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    center: tuple[float, float]      # (cx, cy)


class VehicleTracker:
    """Parses Ultralytics BoT-SORT tracking results and maintains trajectory trails."""

    def __init__(self, max_trail_length: int = 30) -> None:
        self.max_trail_length = int(max_trail_length)
        self.trails: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.max_trail_length)
        )
        self.previous_centers: dict[int, tuple[float, float]] = {}
        self.unique_track_ids: set[int] = set()

    def update_from_result(self, result: Any) -> list[TrackedVehicle]:
        """Extract tracked vehicles from a single Ultralytics Results object.

        Updates per-ID trajectory trails and previous center coordinates.
        """
        tracked: list[TrackedVehicle] = []
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return tracked

        boxes = result.boxes
        if boxes.id is None:
            # No tracking IDs assigned on this frame
            return tracked

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.int().cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.int().cpu().tolist()

        for xyxy, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
            category = VEHICLE_CLASSES.get(int(cls_id))
            if category is None:
                continue

            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            center = (cx, cy)

            trail = self.trails[track_id]
            if len(trail) > 0:
                self.previous_centers[track_id] = trail[-1]
            trail.append(center)
            self.unique_track_ids.add(track_id)

            tracked.append(
                TrackedVehicle(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    category=category,
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    center=center,
                )
            )

        return tracked

    def get_previous_center(self, track_id: int) -> tuple[float, float] | None:
        """Return the previous center point for a given tracking ID, if available."""
        return self.previous_centers.get(track_id)

    def get_trail(self, track_id: int) -> list[tuple[int, int]]:
        """Return integer (x, y) trail points for drawing trajectories."""
        return [(int(round(x)), int(round(y))) for x, y in self.trails.get(track_id, ())]
