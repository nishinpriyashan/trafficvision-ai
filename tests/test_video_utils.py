"""Unit tests for video validation, metadata extraction, and export utilities."""

from pathlib import Path

import cv2
import numpy as np

from utils.export_utils import export_analytics_to_json, export_events_to_csv
from utils.video_utils import (
    get_video_metadata,
    is_supported_video_extension,
    validate_video_file,
)


def _create_synthetic_mp4(path: Path, frames: int = 15, width: int = 320, height: int = 240, fps: float = 15.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 50), (60 + i * 5, 90), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_supported_extensions() -> None:
    assert is_supported_video_extension("traffic.mp4")
    assert is_supported_video_extension("CLIP.AVI")
    assert is_supported_video_extension("cam.mov")
    assert is_supported_video_extension("highway.mkv")
    assert not is_supported_video_extension("image.png")
    assert not is_supported_video_extension("doc.txt")


def test_validate_and_metadata(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    _create_synthetic_mp4(video_path, frames=15, width=320, height=240, fps=15.0)

    ok, msg = validate_video_file(video_path)
    assert ok, msg

    meta = get_video_metadata(video_path)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.frame_count == 15
    assert abs(meta.fps - 15.0) < 0.5


def test_invalid_and_empty_video(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    ok, _ = validate_video_file(empty_file)
    assert not ok

    bad_ext = tmp_path / "not_video.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    ok, _ = validate_video_file(bad_ext)
    assert not ok


def test_csv_and_json_export(tmp_path: Path) -> None:
    events = [
        {
            "tracking_id": 4,
            "vehicle_category": "Car",
            "confidence": 0.89,
            "crossing_direction": "A_to_B",
            "crossing_frame": 42,
            "crossing_timestamp": 1.4,
        }
    ]
    csv_path = tmp_path / "events.csv"
    csv_str = export_events_to_csv(events, csv_path)
    assert "tracking_id,vehicle_category,confidence,crossing_direction,crossing_frame,crossing_timestamp" in csv_str
    assert "4,Car,0.89,A_to_B,42,1.4" in csv_str
    assert csv_path.exists()

    json_path = tmp_path / "report.json"
    json_str = export_analytics_to_json({"total_vehicle_count": 1}, json_path)
    assert '"total_vehicle_count": 1' in json_str
    assert json_path.exists()
