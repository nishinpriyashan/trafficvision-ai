"""Virtual counting line geometry, crossing detection, and Two-Line Speed Zone logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Orientation = Literal["horizontal", "vertical"]
CrossingDirection = Literal["A_to_B", "B_to_A"]


@dataclass
class CountingLineConfig:
    """Configuration for the virtual counting line and optional Two-Line Speed Zone."""

    orientation: Orientation = "horizontal"
    position_ratio: float = 0.55
    color_bgr: tuple[int, int, int] = (0, 215, 255)  # Gold/Amber
    thickness: int = 3
    label_a_to_b: str = "A -> B (Inbound)"
    label_b_to_a: str = "B -> A (Outbound)"
    # Two-Line Speed Zone settings
    enable_speed: bool = True
    speed_line_position_ratio: float = 0.72
    zone_distance_meters: float = 15.0
    speed_limit_kmh: float = 80.0
    speed_line_color_bgr: tuple[int, int, int] = (255, 229, 0)  # Cyan

    def clamped_ratio(self, ratio: float | None = None) -> float:
        """Clamp position ratio to keep the line inside the visible frame."""
        val = self.position_ratio if ratio is None else ratio
        return min(0.95, max(0.05, float(val)))


class LineCrossingDetector:
    """Detects when tracked vehicle centers cross a configurable virtual line.

    Maintains per-track last non-zero side (-1 or +1) and per-direction counted ID sets
    so a vehicle lingering or oscillating near the line is never counted twice in the
    same direction.
    """

    def __init__(
        self,
        config: CountingLineConfig,
        frame_width: int,
        frame_height: int,
        position_ratio_override: float | None = None,
    ) -> None:
        self.config = config
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.ratio = config.clamped_ratio(position_ratio_override)

        if self.config.orientation == "horizontal":
            self.line_coord = int(round(self.frame_height * self.ratio))
            self.start_point = (0, self.line_coord)
            self.end_point = (self.frame_width, self.line_coord)
        else:
            self.line_coord = int(round(self.frame_width * self.ratio))
            self.start_point = (self.line_coord, 0)
            self.end_point = (self.line_coord, self.frame_height)

        # Last known strict side (-1: A side, +1: B side) for each tracking ID
        self._last_side: dict[int, int] = {}
        # Separate sets prevent duplicate counting in each direction
        self.counted_a_to_b: set[int] = set()
        self.counted_b_to_a: set[int] = set()

    def _get_coord(self, point: tuple[float, float]) -> float:
        """Extract the relevant axis coordinate (y for horizontal line, x for vertical line)."""
        return float(point[1]) if self.config.orientation == "horizontal" else float(point[0])

    def _get_side(self, coord: float) -> int:
        """Return -1 if on side A, +1 if on side B, or 0 if exactly on the line."""
        if coord < self.line_coord:
            return -1
        if coord > self.line_coord:
            return 1
        return 0

    def check_crossing(
        self,
        track_id: int,
        prev_center: tuple[float, float] | None,
        curr_center: tuple[float, float],
    ) -> CrossingDirection | None:
        """Evaluate whether `track_id` crossed the virtual line on this step.

        Args:
            track_id: Unique BoT-SORT tracking ID.
            prev_center: Previous (cx, cy) center point, if available.
            curr_center: Current (cx, cy) center point.

        Returns:
            'A_to_B', 'B_to_A', or None if no new crossing occurred.
        """
        curr_side = self._get_side(self._get_coord(curr_center))

        # Seed initial side from prev_center if this track hasn't been seen by the detector yet
        if track_id not in self._last_side and prev_center is not None:
            prev_side = self._get_side(self._get_coord(prev_center))
            if prev_side != 0:
                self._last_side[track_id] = prev_side

        last_side = self._last_side.get(track_id)
        direction: CrossingDirection | None = None

        if last_side is not None and curr_side != 0 and curr_side != last_side:
            if last_side == -1 and curr_side == 1:
                if track_id not in self.counted_a_to_b:
                    self.counted_a_to_b.add(track_id)
                    direction = "A_to_B"
            elif last_side == 1 and curr_side == -1:
                if track_id not in self.counted_b_to_a:
                    self.counted_b_to_a.add(track_id)
                    direction = "B_to_A"

        if curr_side != 0:
            self._last_side[track_id] = curr_side

        return direction


class TwoLineSpeedEstimator:
    """Estimates vehicle speed (km/h) using two parallel virtual lines at a known distance.

    Works bidirectionally: whether a vehicle crosses Line 1 then Line 2, or Line 2 then
    Line 1, speed is computed from the exact frame difference and video FPS.
    """

    def __init__(
        self,
        config: CountingLineConfig,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self.config = config
        self.distance_meters = max(0.5, float(config.zone_distance_meters))
        self.speed_line_detector = LineCrossingDetector(
            config=config,
            frame_width=frame_width,
            frame_height=frame_height,
            position_ratio_override=config.speed_line_position_ratio,
        )
        self.line1_frames: dict[int, int] = {}
        self.line2_frames: dict[int, int] = {}
        self.vehicle_speeds_kmh: dict[int, float] = {}

    def record_line1_crossing(self, track_id: int, frame_index: int, fps: float) -> float | None:
        """Record when a vehicle crosses Line 1 and compute speed if Line 2 was already crossed."""
        if track_id not in self.line1_frames:
            self.line1_frames[track_id] = frame_index
        return self._try_compute_speed(track_id, fps)

    def update_line2(
        self,
        track_id: int,
        prev_center: tuple[float, float] | None,
        curr_center: tuple[float, float],
        frame_index: int,
        fps: float,
    ) -> float | None:
        """Check Line 2 crossing for `track_id` and compute speed if Line 1 was already crossed."""
        direction = self.speed_line_detector.check_crossing(
            track_id=track_id,
            prev_center=prev_center,
            curr_center=curr_center,
        )
        if direction is not None and track_id not in self.line2_frames:
            self.line2_frames[track_id] = frame_index
            return self._try_compute_speed(track_id, fps)
        return None

    def _try_compute_speed(self, track_id: int, fps: float) -> float | None:
        """Compute km/h once both Line 1 and Line 2 crossing frames are known."""
        if track_id in self.vehicle_speeds_kmh:
            return self.vehicle_speeds_kmh[track_id]

        f1 = self.line1_frames.get(track_id)
        f2 = self.line2_frames.get(track_id)
        if f1 is None or f2 is None:
            return None

        delta_frames = abs(f2 - f1)
        safe_fps = fps if fps and fps > 0 else 30.0
        if delta_frames <= 0:
            return None

        delta_seconds = delta_frames / safe_fps
        speed_mps = self.distance_meters / delta_seconds
        speed_kmh = round(speed_mps * 3.6, 1)
        self.vehicle_speeds_kmh[track_id] = speed_kmh
        return speed_kmh
