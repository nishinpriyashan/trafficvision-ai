"""Video validation, metadata extraction, writer creation, and cleanup utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from a video file."""

    path: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return {
            "path": self.path,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 3),
            "codec": self.codec,
        }


def is_supported_video_extension(filename: str | Path) -> bool:
    """Check whether the file extension is in the supported video formats."""
    return Path(filename).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def _decode_fourcc(fourcc_int: int) -> str:
    """Convert OpenCV integer FOURCC code to a readable 4-character string."""
    if fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    cleaned = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)
    return cleaned.strip() or "unknown"


def validate_video_file(file_path: str | Path) -> tuple[bool, str]:
    """Validate that a video file exists, has a supported extension, and contains readable frames."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return False, f"Video file not found: {path}"

    if not is_supported_video_extension(path):
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        return False, f"Unsupported video format '{path.suffix}'. Supported formats: {supported}"

    if path.stat().st_size == 0:
        return False, f"Video file is empty (0 bytes): {path.name}"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, f"Failed to open video '{path.name}'. The codec may be unsupported or file corrupted."

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ret, frame = cap.read()
        if not ret or frame is None or width <= 0 or height <= 0:
            return False, f"Video '{path.name}' contains no readable frames or has invalid dimensions."
    finally:
        cap.release()

    return True, "Valid video file."


def get_video_metadata(file_path: str | Path) -> VideoMetadata:
    """Extract resolution, FPS, frame count, duration, and codec from a video file."""
    path = Path(file_path)
    is_valid, reason = validate_video_file(path)
    if not is_valid:
        raise ValueError(reason)

    cap = cv2.VideoCapture(str(path))
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            # Fallback: count frames sequentially if container metadata omits frame count
            count = 0
            while True:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            frame_count = count

        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = _decode_fourcc(fourcc_int)
        duration_sec = frame_count / fps if fps > 0 else 0.0

        return VideoMetadata(
            path=str(path.resolve()),
            filename=path.name,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            codec=codec,
        )
    finally:
        cap.release()


def create_video_writer(
    output_path: str | Path,
    fps: float,
    width: int,
    height: int,
) -> tuple[cv2.VideoWriter, str]:
    """Create an OpenCV VideoWriter for MP4 output with codec fallback.

    Tries H.264-compatible codecs first for browser playback, then falls back to mp4v.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps and fps > 0 else 30.0

    # Try avc1/H264 first (browser friendly), then mp4v (universal OpenCV fallback)
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer, codec
        writer.release()

    raise RuntimeError(
        f"Unable to initialize VideoWriter for '{path}' with dimensions {width}x{height}."
    )


def resize_frame_for_display(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Resize a BGR frame for UI display while preserving aspect ratio."""
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width or max_width <= 0:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def cleanup_directory(directory: str | Path, max_age_hours: float | None = None) -> int:
    """Safely remove temporary files in a directory, optionally filtered by age."""
    target = Path(directory)
    if not target.exists() or not target.is_dir():
        return 0

    removed = 0
    now = time.time()
    for item in target.iterdir():
        if not item.is_file():
            continue
        if max_age_hours is not None:
            age_hours = (now - item.stat().st_mtime) / 3600.0
            if age_hours < max_age_hours:
                continue
        try:
            item.unlink()
            removed += 1
        except OSError:
            # File may still be held by another handle; skip safely
            pass
    return removed
