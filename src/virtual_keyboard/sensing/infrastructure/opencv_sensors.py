"""OpenCV-backed webcam and video-file sensor adapters (anti-corruption layer)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from virtual_keyboard.sensing.api.contracts import (
    SensorBackend,
    SensorBackendUnavailableError,
    SensorCapabilities,
    SensorConfig,
    SensorError,
    SensorFrame,
)
from virtual_keyboard.sensing.infrastructure._clock import MonotonicTimestampClock


def _load_cv2(cv2_module: Any | None) -> Any:
    if cv2_module is not None:
        return cv2_module
    try:
        import cv2
    except ImportError as exc:
        raise SensorBackendUnavailableError(
            "OpenCV (cv2) is required for webcam/video sensing. "
            'Install it with: pip install -e ".[vision]" '
            '(or ".[vision-headless]" for headless environments).'
        ) from exc
    return cv2


def _bgr_to_rgb(frame: np.ndarray, cv2_mod: Any) -> np.ndarray:
    """Convert BGR frame to contiguous unflipped uint8 RGB."""
    cvt = getattr(cv2_mod, "cvtColor", None)
    code = getattr(cv2_mod, "COLOR_BGR2RGB", None)
    rgb = cvt(frame, code) if callable(cvt) and code is not None else frame[:, :, ::-1]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


class WebcamSensor:
    """Captures unflipped RGB frames from a local webcam via OpenCV."""

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        cv2_module: Any | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._config = config or SensorConfig(backend="webcam")
        self._cv2_override = cv2_module
        self._cv2: Any | None = None
        self._cap: Any | None = None
        self._clock_ms = clock_ms or (lambda: time.monotonic_ns() // 1_000_000)
        self._mono_clock = MonotonicTimestampClock()
        self._frame_index = 0
        self._capabilities = SensorCapabilities(
            has_rgb=True,
            has_ir=False,
            has_depth=False,
            provides_3d_hands=False,
            backend_name="webcam",
        )

    @property
    def capabilities(self) -> SensorCapabilities:
        return self._capabilities

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    def open(self) -> None:
        if self._cap is not None:
            return
        cv2_mod = _load_cv2(self._cv2_override)
        cap = cv2_mod.VideoCapture(self._config.camera_index)
        if not cap.isOpened():
            cap.release()
            raise SensorBackendUnavailableError(
                f"Failed to open webcam at camera_index={self._config.camera_index}"
            )
        for prop_name, value in (
            ("CAP_PROP_FRAME_WIDTH", self._config.width),
            ("CAP_PROP_FRAME_HEIGHT", self._config.height),
            ("CAP_PROP_FPS", self._config.fps),
        ):
            prop_id = getattr(cv2_mod, prop_name, None)
            if prop_id is not None:
                cap.set(prop_id, value)

        self._cv2 = cv2_mod
        self._cap = cap
        self._frame_index = 0
        self._mono_clock.reset()

    def read(self) -> SensorFrame | None:
        if self._cap is None or self._cv2 is None:
            raise SensorError("WebcamSensor is not open; call open() before read()")
        if self._config.max_frames is not None and self._frame_index >= self._config.max_frames:
            return None

        ok, bgr_frame = self._cap.read()
        if not ok or bgr_frame is None:
            return None

        rgb = _bgr_to_rgb(bgr_frame, self._cv2)
        height, width = rgb.shape[:2]
        timestamp_ms = self._mono_clock.next_ms(self._clock_ms())
        idx = self._frame_index
        self._frame_index += 1

        return SensorFrame(
            timestamp_ms=timestamp_ms,
            width=width,
            height=height,
            rgb=rgb,
            frame_index=idx,
            metadata={
                "source": "webcam",
                "camera_index": self._config.camera_index,
                "mirror_hud": self._config.mirror_hud,
            },
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cv2 = None

    def __enter__(self) -> SensorBackend:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class VideoFileSensor:
    """Replays prerecorded video files as unflipped RGB frames via OpenCV."""

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        cv2_module: Any | None = None,
    ) -> None:
        self._config = config or SensorConfig(backend="video")
        self._cv2_override = cv2_module
        self._cv2: Any | None = None
        self._cap: Any | None = None
        self._step_ms = max(1, round(1000 / self._config.fps))
        self._mono_clock = MonotonicTimestampClock()
        self._frame_index = 0
        self._capabilities = SensorCapabilities(
            has_rgb=True,
            has_ir=False,
            has_depth=False,
            provides_3d_hands=False,
            backend_name="video",
        )

    @property
    def capabilities(self) -> SensorCapabilities:
        return self._capabilities

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    def open(self) -> None:
        if self._cap is not None:
            return
        if not self._config.video_path:
            raise SensorError("video_path must be set when using VideoFileSensor")
        path = Path(self._config.video_path)
        if not path.is_file():
            raise SensorError(f"Video file not found: {path}")

        cv2_mod = _load_cv2(self._cv2_override)
        cap = cv2_mod.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise SensorBackendUnavailableError(f"Failed to open video file: {path}")

        self._cv2 = cv2_mod
        self._cap = cap
        self._frame_index = 0
        self._mono_clock.reset()

    def read(self) -> SensorFrame | None:
        if self._cap is None or self._cv2 is None:
            raise SensorError("VideoFileSensor is not open; call open() before read()")
        if self._config.max_frames is not None and self._frame_index >= self._config.max_frames:
            return None

        ok, bgr_frame = self._cap.read()
        if (not ok or bgr_frame is None) and self._config.loop_video:
            pos_prop = getattr(self._cv2, "CAP_PROP_POS_FRAMES", None)
            if pos_prop is not None:
                self._cap.set(pos_prop, 0)
            ok, bgr_frame = self._cap.read()

        if not ok or bgr_frame is None:
            return None

        rgb = _bgr_to_rgb(bgr_frame, self._cv2)
        height, width = rgb.shape[:2]

        msec_prop = getattr(self._cv2, "CAP_PROP_POS_MSEC", None)
        raw_msec = self._cap.get(msec_prop) if msec_prop is not None else 0.0
        candidate_ms = (
            int(round(raw_msec)) if raw_msec and raw_msec > 0 else self._frame_index * self._step_ms
        )
        timestamp_ms = self._mono_clock.next_ms(candidate_ms)
        idx = self._frame_index
        self._frame_index += 1

        return SensorFrame(
            timestamp_ms=timestamp_ms,
            width=width,
            height=height,
            rgb=rgb,
            frame_index=idx,
            metadata={
                "source": "video",
                "video_path": self._config.video_path,
                "mirror_hud": self._config.mirror_hud,
            },
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cv2 = None

    def __enter__(self) -> SensorBackend:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
