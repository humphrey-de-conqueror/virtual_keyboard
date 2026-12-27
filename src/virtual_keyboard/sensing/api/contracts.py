"""Public contracts and DTOs for the sensing domain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


class SensorError(RuntimeError):
    """Base error raised by sensor backends."""


class SensorBackendUnavailableError(SensorError):
    """Raised when a requested sensor backend or device cannot be opened."""


@dataclass(frozen=True)
class SensorCapabilities:
    """Advertises what streams and features a sensor backend provides."""

    has_rgb: bool = True
    has_ir: bool = False
    has_depth: bool = False
    provides_3d_hands: bool = False
    backend_name: str = ""


@dataclass(frozen=True)
class CameraDeviceInfo:
    """Metadata describing a discovered OS camera device node (e.g., ``/dev/video0``)."""

    index: int
    device_path: str = ""
    name: str = ""
    readable: bool = True
    is_capture: bool | None = None

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"CameraDeviceInfo.index must be >= 0, got {self.index}")


@dataclass(frozen=True)
class SensorConfig:
    """Typed configuration aligned with ``[sensor]`` in ``config.example.toml``."""

    backend: str = "webcam"
    camera_index: int = 0
    video_path: str = ""
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror_hud: bool = True
    max_frames: int | None = None
    loop_video: bool = False
    auto_fallback_camera: bool = True
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError(f"width must be > 0, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"height must be > 0, got {self.height}")
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")
        if self.camera_index < 0:
            raise ValueError(f"camera_index must be >= 0, got {self.camera_index}")
        if self.max_frames is not None and self.max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {self.max_frames}")


@dataclass(frozen=True)
class SensorFrame:
    """Immutable multi-stream frame emitted by a ``SensorBackend``.

    ``rgb`` (when present) must be an unflipped ``(height, width, 3)`` ``uint8`` array
    so downstream hand tracking preserves anatomical Left/Right handedness.
    """

    timestamp_ms: int
    width: int
    height: int
    rgb: np.ndarray | None = None
    ir: np.ndarray | None = None
    depth: np.ndarray | None = None
    frame_index: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {self.timestamp_ms}")
        if self.width <= 0:
            raise ValueError(f"width must be > 0, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"height must be > 0, got {self.height}")
        if self.frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {self.frame_index}")
        if self.rgb is None and self.ir is None and self.depth is None:
            raise ValueError("SensorFrame must contain at least one stream (rgb, ir, or depth)")

        if self.rgb is not None:
            expected_rgb = (self.height, self.width, 3)
            if self.rgb.ndim != 3 or self.rgb.shape != expected_rgb:
                raise ValueError(
                    f"rgb must have shape {expected_rgb}, got {self.rgb.shape}"
                )
            if self.rgb.dtype != np.uint8:
                raise ValueError(f"rgb must have dtype uint8, got {self.rgb.dtype}")

        expected_2d = (self.height, self.width)
        if self.ir is not None and (self.ir.ndim != 2 or self.ir.shape != expected_2d):
            raise ValueError(f"ir must have shape {expected_2d}, got {self.ir.shape}")
        if self.depth is not None and (
            self.depth.ndim != 2 or self.depth.shape != expected_2d
        ):
            raise ValueError(f"depth must have shape {expected_2d}, got {self.depth.shape}")


@runtime_checkable
class SensorBackend(Protocol):
    """Pluggable sensor contract implemented by webcam, video, synthetic, and IR/depth adapters."""

    @property
    def capabilities(self) -> SensorCapabilities: ...

    @property
    def is_open(self) -> bool: ...

    def open(self) -> None: ...

    def read(self) -> SensorFrame | None: ...

    def close(self) -> None: ...

    def __enter__(self) -> SensorBackend: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
