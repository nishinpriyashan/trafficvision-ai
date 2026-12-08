"""Device detection and GPU/CPU selection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


DeviceOption = Literal["auto", "cuda", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware acceleration summary for inference."""

    cuda_available: bool
    device_name: str
    vram_gb: float | None
    recommended_device: str
    torch_version: str


def get_device_info() -> DeviceInfo:
    """Inspect PyTorch and CUDA availability and return hardware details."""
    cuda_available = torch.cuda.is_available()
    device_name = "CPU"
    vram_gb: float | None = None
    recommended = "cpu"

    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            device_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
            recommended = "cuda:0"
        except Exception:
            cuda_available = False
            device_name = "CPU (CUDA probe failed)"
            recommended = "cpu"

    return DeviceInfo(
        cuda_available=cuda_available,
        device_name=device_name,
        vram_gb=vram_gb,
        recommended_device=recommended,
        torch_version=torch.__version__,
    )


def resolve_device(requested: str = "auto") -> tuple[str, str | None]:
    """Resolve requested device ('auto', 'cuda', 'cpu') to a valid torch device string.

    Returns:
        Tuple of (resolved_device, optional_warning_message).
    """
    req = (requested or "auto").strip().lower()
    info = get_device_info()

    if req == "cpu":
        return "cpu", None

    if req in ("cuda", "cuda:0", "gpu"):
        if info.cuda_available:
            return "cuda:0", None
        return "cpu", "CUDA was requested but is unavailable on this system. Falling back to CPU."

    # "auto"
    return info.recommended_device, None
