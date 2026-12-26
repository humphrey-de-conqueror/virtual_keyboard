"""Abstract base class for future IR and depth camera sensor adapters."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from virtual_keyboard.sensing.api.contracts import (
    SensorBackend,
    SensorCapabilities,
    SensorConfig,
    SensorError,
    SensorFrame,
)
from virtual_keyboard.sensing.infrastructure._clock import MonotonicTimestampClock

StreamTuple = tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]


class IRDepthSensorBase(ABC):
    """Reusable lifecycle base for IR, stereo-IR, and RGB-D depth cameras."""

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._config = config or SensorConfig(backend="ir_depth")
        self._clock_ms = clock_ms or (lambda: time.monotonic_ns() // 1_000_000)
        self._mono_clock = MonotonicTimestampClock()
        self._frame_index = 0
        self._is_open = False

    @property
    def capabilities(self) -> SensorCapabilities:
        return SensorCapabilities(
            has_rgb=False,
            has_ir=True,
            has_depth=True,
            provides_3d_hands=False,
            backend_name="ir_depth",
        )

    @property
    def is_open(self) -> bool:
        return self._is_open

    def open(self) -> None:
        if self._is_open:
            return
        self._open_device()
        self._frame_index = 0
        self._mono_clock.reset()
        self._is_open = True

    def read(self) -> SensorFrame | None:
        if not self._is_open:
            raise SensorError(f"{type(self).__name__} is not open; call open() before read()")
        if self._config.max_frames is not None and self._frame_index >= self._config.max_frames:
            return None

        streams = self._read_streams()
        if streams is None:
            return None
        rgb, ir, depth = streams
        width, height = self._infer_dimensions(rgb, ir, depth)
        timestamp_ms = self._mono_clock.next_ms(self._clock_ms())
        idx = self._frame_index
        self._frame_index += 1

        return SensorFrame(
            timestamp_ms=timestamp_ms,
            width=width,
            height=height,
            rgb=rgb,
            ir=ir,
            depth=depth,
            frame_index=idx,
            metadata={
                "source": self.capabilities.backend_name,
                "mirror_hud": self._config.mirror_hud,
            },
        )

    def close(self) -> None:
        if self._is_open:
            self._close_device()
            self._is_open = False

    def __enter__(self) -> SensorBackend:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @abstractmethod
    def _open_device(self) -> None:
        """Open the underlying IR/depth device."""

    @abstractmethod
    def _read_streams(self) -> StreamTuple | None:
        """Return ``(rgb, ir, depth)`` arrays or ``None`` at end-of-stream."""

    @abstractmethod
    def _close_device(self) -> None:
        """Release the underlying IR/depth device."""

    @staticmethod
    def _infer_dimensions(
        rgb: np.ndarray | None,
        ir: np.ndarray | None,
        depth: np.ndarray | None,
    ) -> tuple[int, int]:
        for stream in (rgb, ir, depth):
            if stream is not None and stream.ndim >= 2:
                return int(stream.shape[1]), int(stream.shape[0])
        raise SensorError("IR/depth backend returned no valid streams")

    @staticmethod
    def normalize_ir_to_uint8(ir: np.ndarray) -> np.ndarray:
        """Scale 16-bit or floating-point IR intensities safely into uint8 [0, 255]."""
        arr = np.asarray(ir, dtype=np.float32)
        if arr.size == 0:
            return np.zeros_like(arr, dtype=np.uint8)
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi <= lo:
            return np.zeros(arr.shape, dtype=np.uint8)
        scaled = (arr - lo) * (255.0 / (hi - lo))
        return np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def depth_to_meters(depth: np.ndarray, depth_scale: float = 0.001) -> np.ndarray:
        """Convert raw depth units to float32 meters, clamping negative values to 0.0."""
        arr = np.asarray(depth, dtype=np.float32) * np.float32(depth_scale)
        return np.maximum(arr, np.float32(0.0))
