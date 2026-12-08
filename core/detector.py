"""YOLO11n vehicle detector module."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Keep Ultralytics config inside the workspace if not explicitly configured
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("temp/.ultralytics").resolve()))

import torch
from ultralytics import YOLO

from utils.device_utils import resolve_device


# Official COCO class IDs for target vehicle categories
VEHICLE_CLASSES: dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    6: "Train",
    7: "Truck",
}

# Distinct BGR colors for OpenCV bounding boxes and labels
CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Car": (246, 130, 59),        # Electric Blue (#3B82F6)
    "Motorcycle": (94, 197, 34),  # Emerald Green (#22C55E)
    "Bus": (11, 158, 245),        # Amber (#F59E0B)
    "Train": (212, 182, 6),       # Cyan (#06B6D4)
    "Truck": (247, 85, 168),      # Violet (#A855F7)
}

# Matching hex colors for Plotly charts and UI badges
CATEGORY_COLORS_HEX: dict[str, str] = {
    "Car": "#3B82F6",
    "Motorcycle": "#22C55E",
    "Bus": "#F59E0B",
    "Train": "#06B6D4",
    "Truck": "#A855F7",
}

DEFAULT_MODEL_PATH = Path("models/yolo11n.pt")
ALT_MODEL_PATH = Path("models/yolov11n.pt")


def find_or_resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Locate the YOLO11n weights file, checking models/ directory."""
    if model_path is not None:
        candidate = Path(model_path)
        if candidate.exists():
            return candidate

    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    if ALT_MODEL_PATH.exists():
        return ALT_MODEL_PATH

    # Ultralytics can download 'yolo11n.pt' to the given path if network is available
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DEFAULT_MODEL_PATH


class VehicleDetector:
    """Wrapper around Ultralytics YOLO11n for vehicle detection and tracking."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "auto",
        conf_threshold: float = 0.35,
        imgsz: int = 640,
        enabled_categories: list[str] | None = None,
    ) -> None:
        self.model_path = find_or_resolve_model_path(model_path)
        self.device, self.device_warning = resolve_device(device)
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.enabled_categories = enabled_categories or list(VEHICLE_CLASSES.values())
        self.model: YOLO | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the YOLO11n model onto the configured device."""
        try:
            # If the weights file doesn't exist yet, pass 'yolo11n.pt' or target path
            load_target = str(self.model_path)
            self.model = YOLO(load_target)
            # Move model to target device if supported
            if self.device != "cpu" and torch.cuda.is_available():
                self.model.to(self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO11n model from '{self.model_path}'. "
                f"Ensure the weights file exists or internet access is available for initial download. "
                f"Details: {exc}"
            ) from exc

    @property
    def enabled_class_ids(self) -> list[int]:
        """Return COCO class IDs corresponding to the enabled vehicle categories."""
        enabled_set = {cat.strip().lower() for cat in self.enabled_categories}
        ids = [cid for cid, name in VEHICLE_CLASSES.items() if name.lower() in enabled_set]
        return ids if ids else list(VEHICLE_CLASSES.keys())

    def track_frame(
        self,
        frame: Any,
        tracker_config: str = "botsort.yaml",
    ) -> Any:
        """Run YOLO11n + BoT-SORT persistent tracking on a single BGR frame.

        Handles CUDA out-of-memory errors by falling back to CPU automatically.
        """
        if self.model is None:
            raise RuntimeError("YOLO11n model is not initialized.")

        try:
            results = self.model.track(
                frame,
                persist=True,
                tracker=tracker_config,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                classes=self.enabled_class_ids,
                device=self.device,
                verbose=False,
            )
            return results[0] if results else None
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device != "cpu":
                torch.cuda.empty_cache()
                self.device = "cpu"
                self.device_warning = "CUDA out of memory; switched inference to CPU."
                self.model.to("cpu")
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker=tracker_config,
                    conf=self.conf_threshold,
                    imgsz=self.imgsz,
                    classes=self.enabled_class_ids,
                    device="cpu",
                    verbose=False,
                )
                return results[0] if results else None
            raise
