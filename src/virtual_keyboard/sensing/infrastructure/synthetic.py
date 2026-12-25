"""Pure-NumPy synthetic sensor backend for headless testing and demos."""

from __future__ import annotations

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

FrameGenerator = Callable[[int, int, int], np.ndarray]


class SyntheticSensor:
    """Generates deterministic RGB frames (and optional IR/depth) without hardware."""

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        frame_generator: FrameGenerator | None = None,
    ) -> None:
        self._config = config or SensorConfig(backend="synthetic")
        self._frame_generator = frame_generator
        self._include_ir = bool(self._config.extra.get("include_ir", False))
        self._include_depth = bool(self._config.extra.get("include_depth", False))
        self._step_ms = max(1, round(1000 / self._config.fps))
        self._clock = MonotonicTimestampClock()
        self._frame_index = 0
        self._is_open = False
        self._was_opened = False
        self._capabilities = SensorCapabilities(
            has_rgb=True,
            has_ir=self._include_ir,
            has_depth=self._include_depth,
            provides_3d_hands=False,
            backend_name="synthetic",
        )

    @property
    def capabilities(self) -> SensorCapabilities:
        return self._capabilities

    @property
    def is_open(self) -> bool:
        return self._is_open

    def open(self) -> None:
        self._frame_index = 0
        self._clock.reset()
        self._is_open = True
        self._was_opened = True

    def read(self) -> SensorFrame | None:
        if not self._is_open:
            if self._was_opened:
                return None
            raise SensorError("SyntheticSensor is not open; call open() before read()")
        if self._config.max_frames is not None and self._frame_index >= self._config.max_frames:
            return None

        idx = self._frame_index
        height = self._config.height
        width = self._config.width

        if self._frame_generator is not None:
            rgb = np.ascontiguousarray(self._frame_generator(idx, width, height), dtype=np.uint8)
        else:
            rgb = self._default_rgb_frame(idx, width, height)

        ir = self._default_ir_frame(idx, width, height) if self._include_ir else None
        depth = self._default_depth_frame(idx, width, height) if self._include_depth else None
        timestamp_ms = self._clock.next_ms(idx * self._step_ms)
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
                "source": "synthetic",
                "mirror_hud": self._config.mirror_hud,
            },
        )

    def close(self) -> None:
        self._is_open = False

    def __enter__(self) -> SensorBackend:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @staticmethod
    def _default_rgb_frame(frame_index: int, width: int, height: int) -> np.ndarray:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        x_grad = np.linspace(0, 255, width, dtype=np.uint8)
        y_grad = np.linspace(0, 255, height, dtype=np.uint8)
        frame[:, :, 0] = x_grad[np.newaxis, :]
        frame[:, :, 1] = y_grad[:, np.newaxis]
        frame[:, :, 2] = (frame_index * 17) % 256

        # Moving square marker so consecutive frames differ deterministically.
        box = max(2, min(width, height) // 16)
        cx = (frame_index * max(1, box // 2)) % max(1, width - box)
        cy = (frame_index * max(1, box // 3)) % max(1, height - box)
        frame[cy : cy + box, cx : cx + box] = (240, 240, 240)
        return frame

    @staticmethod
    def _default_ir_frame(frame_index: int, width: int, height: int) -> np.ndarray:
        base = np.linspace(20, 220, width, dtype=np.uint8)
        frame = np.tile(base, (height, 1))
        offset = frame_index % 32
        return np.roll(frame, shift=offset, axis=1)

    @staticmethod
    def _default_depth_frame(frame_index: int, width: int, height: int) -> np.ndarray:
        plane = np.linspace(0.4, 1.2, height, dtype=np.float32)[:, np.newaxis]
        depth = np.repeat(plane, width, axis=1)
        jitter = np.float32((frame_index % 5) * 0.01)
        return depth + jitter
