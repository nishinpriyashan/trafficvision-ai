"""Sequential frame-by-frame video processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Generator

import cv2
import numpy as np

from core.analytics import build_analytics_report
from core.detector import CATEGORY_COLORS_BGR, VEHICLE_CLASSES, VehicleDetector
from core.line_crossing import CountingLineConfig
from core.tracker import TrackedVehicle, VehicleTracker
from core.vehicle_counter import VehicleCounter
from utils.video_utils import (
    VideoMetadata,
    create_video_writer,
    get_video_metadata,
)


@dataclass
class ProcessingConfig:
    """User-configurable parameters for video detection, tracking, and rendering."""

    conf_threshold: float = 0.35
    imgsz: int = 640
    enabled_categories: list[str] = field(
        default_factory=lambda: list(VEHICLE_CLASSES.values())
    )
    line_config: CountingLineConfig = field(default_factory=CountingLineConfig)
    show_boxes: bool = True
    show_ids: bool = True
    show_trails: bool = True
    device: str = "auto"
    tracker_config: str = "botsort.yaml"


@dataclass
class FrameUpdate:
    """Live state yielded during frame-by-frame processing."""

    frame_index: int
    total_frames: int
    progress: float
    processing_fps: float
    active_tracks: int
    original_frame_rgb: np.ndarray
    annotated_frame_rgb: np.ndarray
    counts_snapshot: dict[str, Any]


@dataclass
class ProcessingResult:
    """Final result produced after processing completes or is stopped."""

    output_video_path: str
    codec_used: str
    events: list[dict[str, Any]]
    analytics_report: dict[str, Any]
    cancelled: bool = False
    error_message: str | None = None


def draw_annotations(
    frame: np.ndarray,
    tracked_vehicles: list[TrackedVehicle],
    tracker: VehicleTracker,
    counter: VehicleCounter,
    config: ProcessingConfig,
) -> np.ndarray:
    """Render bounding boxes, tracking IDs, trails, counting line, and HUD onto a frame."""
    annotated = frame.copy()
    line_det = counter.line_detector

    # 1. Draw virtual counting line & direction labels
    cv2.line(
        annotated,
        line_det.start_point,
        line_det.end_point,
        line_det.config.color_bgr,
        line_det.config.thickness,
        cv2.LINE_AA,
    )

    h, w = annotated.shape[:2]
    if line_det.config.orientation == "horizontal":
        ly = line_det.line_coord
        cv2.putText(
            annotated,
            "A",
            (14, max(24, ly - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            line_det.config.color_bgr,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "B",
            (14, min(h - 10, ly + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            line_det.config.color_bgr,
            2,
            cv2.LINE_AA,
        )
    else:
        lx = line_det.line_coord
        cv2.putText(
            annotated,
            "A",
            (max(10, lx - 24), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            line_det.config.color_bgr,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "B",
            (min(w - 24, lx + 10), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            line_det.config.color_bgr,
            2,
            cv2.LINE_AA,
        )

    # 1b. Draw Speed Zone Line 2 (if enabled)
    if counter.speed_estimator is not None:
        s_det = counter.speed_estimator.speed_line_detector
        cv2.line(
            annotated,
            s_det.start_point,
            s_det.end_point,
            s_det.config.speed_line_color_bgr,
            max(2, s_det.config.thickness - 1),
            cv2.LINE_AA,
        )
        zone_lbl = f"Speed Zone ({counter.speed_estimator.distance_meters:.1f}m)"
        if s_det.config.orientation == "horizontal":
            cv2.putText(
                annotated,
                zone_lbl,
                (14, max(24, s_det.line_coord - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                s_det.config.speed_line_color_bgr,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                annotated,
                zone_lbl,
                (min(w - 180, s_det.line_coord + 10), max(28, h - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                s_det.config.speed_line_color_bgr,
                2,
                cv2.LINE_AA,
            )

    # 2. Draw tracking trails, bounding boxes, and IDs
    for vehicle in tracked_vehicles:
        color = CATEGORY_COLORS_BGR.get(vehicle.category, (246, 130, 59))
        x1, y1, x2, y2 = vehicle.bbox
        cx, cy = int(round(vehicle.center[0])), int(round(vehicle.center[1]))

        if config.show_trails:
            trail_pts = tracker.get_trail(vehicle.track_id)
            if len(trail_pts) >= 2:
                pts_array = np.array(trail_pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts_array], False, color, 2, cv2.LINE_AA)

        if config.show_boxes:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)

        if config.show_ids or config.show_boxes:
            conf_pct = int(round(vehicle.confidence * 100))
            speed_kmh = counter.get_vehicle_speed(vehicle.track_id)
            speed_suffix = f" | {speed_kmh:.0f} km/h" if speed_kmh is not None else ""
            is_speeding = (
                speed_kmh is not None
                and speed_kmh > counter.line_config.speed_limit_kmh
            )
            label_bg = (68, 68, 239) if is_speeding else color

            if config.show_ids:
                label = f"ID:{vehicle.track_id} {vehicle.category} {conf_pct}%{speed_suffix}"
            else:
                label = f"{vehicle.category} {conf_pct}%{speed_suffix}"

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
            )
            label_y1 = max(0, y1 - th - baseline - 6)
            label_y2 = max(th + baseline + 6, y1)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + tw + 8, label_y2),
                label_bg,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    # 3. Draw compact top-left HUD overlay with live counts
    snapshot = counter.get_counts_snapshot()
    speed_hud = (
        f" | Avg: {snapshot['avg_speed_kmh']:.1f} km/h"
        if counter.speed_estimator is not None
        else ""
    )
    hud_lines = [
        f"Total: {snapshot['total']} (A->B: {snapshot['directions']['A_to_B']} | B->A: {snapshot['directions']['B_to_A']}){speed_hud}",
        (
            f"Car: {snapshot['categories']['Car']}  "
            f"Moto: {snapshot['categories']['Motorcycle']}  "
            f"Bus: {snapshot['categories']['Bus']}  "
            f"Train: {snapshot['categories']['Train']}  "
            f"Truck: {snapshot['categories']['Truck']}"
        ),
    ]
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (540, 68), (16, 24, 39), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
    cv2.putText(
        annotated, hud_lines[0], (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (248, 250, 252), 1, cv2.LINE_AA
    )
    cv2.putText(
        annotated, hud_lines[1], (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (148, 163, 184), 1, cv2.LINE_AA
    )

    return annotated


def process_video_stream(
    input_video_path: str | Path,
    output_video_path: str | Path,
    config: ProcessingConfig,
    detector: VehicleDetector | None = None,
    should_stop: Callable[[], bool] | None = None,
    yield_every_n_frames: int = 1,
) -> Generator[FrameUpdate, None, ProcessingResult]:
    """Process a video frame-by-frame, yielding live updates and returning final results.

    Can be iterated to consume `FrameUpdate` objects; the generator's `StopIteration.value`
    is the `ProcessingResult` (or use `run_video_processing` helper).
    """
    metadata: VideoMetadata = get_video_metadata(input_video_path)

    if detector is None:
        detector = VehicleDetector(
            device=config.device,
            conf_threshold=config.conf_threshold,
            imgsz=config.imgsz,
            enabled_categories=config.enabled_categories,
        )
    else:
        detector.conf_threshold = config.conf_threshold
        detector.imgsz = config.imgsz
        detector.enabled_categories = config.enabled_categories

    tracker = VehicleTracker(max_trail_length=30)
    counter = VehicleCounter(
        line_config=config.line_config,
        frame_width=metadata.width,
        frame_height=metadata.height,
    )

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {input_video_path}")

    writer, codec_used = create_video_writer(
        output_path=output_video_path,
        fps=metadata.fps,
        width=metadata.width,
        height=metadata.height,
    )

    frame_index = 0
    cancelled = False
    start_time = time.perf_counter()

    try:
        while True:
            if should_stop is not None and should_stop():
                cancelled = True
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_index += 1

            # Run persistent YOLO11n + BoT-SORT tracking
            raw_result = detector.track_frame(frame, tracker_config=config.tracker_config)
            tracked_vehicles = tracker.update_from_result(raw_result)

            # Update virtual line crossing counts
            counter.update(
                tracked_vehicles=tracked_vehicles,
                previous_centers=tracker.previous_centers,
                frame_index=frame_index,
                fps=metadata.fps,
            )

            # Annotate and write to output MP4
            annotated_bgr = draw_annotations(
                frame=frame,
                tracked_vehicles=tracked_vehicles,
                tracker=tracker,
                counter=counter,
                config=config,
            )
            writer.write(annotated_bgr)

            elapsed = max(1e-6, time.perf_counter() - start_time)
            proc_fps = frame_index / elapsed
            total = max(metadata.frame_count, frame_index)
            progress = min(1.0, frame_index / float(total))

            if frame_index == 1 or frame_index % max(1, yield_every_n_frames) == 0:
                yield FrameUpdate(
                    frame_index=frame_index,
                    total_frames=total,
                    progress=progress,
                    processing_fps=proc_fps,
                    active_tracks=len(tracked_vehicles),
                    original_frame_rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    annotated_frame_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                    counts_snapshot=counter.get_counts_snapshot(),
                )
    finally:
        cap.release()
        writer.release()

    total_elapsed = max(1e-6, time.perf_counter() - start_time)
    avg_fps = frame_index / total_elapsed if frame_index > 0 else 0.0
    events_dicts = [ev.to_dict() for ev in counter.events]

    vehicle_speeds = (
        dict(counter.speed_estimator.vehicle_speeds_kmh)
        if counter.speed_estimator is not None
        else {}
    )
    analytics_report = build_analytics_report(
        events=events_dicts,
        category_counts=counter.category_counts,
        direction_counts=counter.direction_counts,
        total_unique_counted=counter.total_count,
        unique_tracked_vehicles=len(tracker.unique_track_ids),
        processed_frames=frame_index,
        processing_fps=avg_fps,
        video_metadata=metadata,
        vehicle_speeds_kmh=vehicle_speeds,
        speed_enabled=config.line_config.enable_speed,
        speed_limit_kmh=config.line_config.speed_limit_kmh,
    )

    return ProcessingResult(
        output_video_path=str(Path(output_video_path).resolve()),
        codec_used=codec_used,
        events=events_dicts,
        analytics_report=analytics_report,
        cancelled=cancelled,
    )


def run_video_processing(
    input_video_path: str | Path,
    output_video_path: str | Path,
    config: ProcessingConfig,
    detector: VehicleDetector | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_frame: Callable[[FrameUpdate], None] | None = None,
    yield_every_n_frames: int = 2,
) -> ProcessingResult:
    """Convenience wrapper that drives `process_video_stream` and returns `ProcessingResult`."""
    gen = process_video_stream(
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        config=config,
        detector=detector,
        should_stop=should_stop,
        yield_every_n_frames=yield_every_n_frames,
    )
    try:
        while True:
            update = next(gen)
            if on_frame is not None:
                on_frame(update)
    except StopIteration as stop:
        return stop.value
