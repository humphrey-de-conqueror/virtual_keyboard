"""MediaPipe Tasks API anti-corruption adapter for HandLandmarker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from virtual_keyboard.hand_tracking.api.contracts import (
    LANDMARK_COUNT,
    Handedness,
    HandObservation,
    HandTracker,
    HandTrackerUnavailableError,
    HandTrackingError,
    Point3D,
    TrackerConfig,
)
from virtual_keyboard.hand_tracking.infrastructure.model_cache import (
    ensure_hand_landmarker_model,
)
from virtual_keyboard.sensing.api import SensorFrame


def _load_mediapipe(mp_module: Any | None) -> Any:
    if mp_module is not None:
        return mp_module
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise HandTrackerUnavailableError(
            "MediaPipe (>=1.0) is required for MediaPipeHandTracker. "
            'Install it with: pip install -e ".[vision]" '
            '(or ".[vision-headless]" for headless environments).'
        ) from exc
    return mp


def _resolve_tasks_namespaces(mp_mod: Any) -> tuple[Any, Any]:
    tasks_ns = getattr(mp_mod, "tasks", None)
    base_options_cls = getattr(tasks_ns, "BaseOptions", None) if tasks_ns is not None else None
    vision_ns = getattr(tasks_ns, "vision", None) if tasks_ns is not None else None
    if base_options_cls is None or vision_ns is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        base_options_cls = base_options_cls or mp_python.BaseOptions
        vision_ns = vision_ns or mp_vision
    return base_options_cls, vision_ns


def _parse_handedness(handedness_entry: Any) -> tuple[Handedness, float]:
    if not handedness_entry:
        return Handedness.UNKNOWN, 1.0
    cat = handedness_entry[0]
    label = str(getattr(cat, "category_name", getattr(cat, "label", ""))).strip().lower()
    score_raw = getattr(cat, "score", 1.0)
    confidence = max(0.0, min(1.0, float(score_raw)))
    if label == "left":
        return Handedness.LEFT, confidence
    if label == "right":
        return Handedness.RIGHT, confidence
    return Handedness.UNKNOWN, confidence


def _convert_landmarks(raw_landmarks: Sequence[Any]) -> tuple[Point3D, ...]:
    return tuple(
        Point3D(x=float(lm.x), y=float(lm.y), z=float(getattr(lm, "z", 0.0)))
        for lm in raw_landmarks
    )


class MediaPipeHandTracker:
    """Runs MediaPipe Tasks ``HandLandmarker`` in ``RunningMode.VIDEO``."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        *,
        mp_module: Any | None = None,
        landmarker: Any | None = None,
    ) -> None:
        self._config = config or TrackerConfig(backend="mediapipe")
        self._mp_override = mp_module
        self._mp: Any | None = mp_module
        self._landmarker: Any | None = landmarker
        self._active_delegate: str = "injected" if landmarker is not None else ""
        self._last_ts_ms: int | None = None

    @property
    def active_delegate(self) -> str:
        """Delegate actually active ('cpu', 'gpu', 'injected', or '' before init)."""
        return self._active_delegate

    def _create_landmarker(self, mp_mod: Any) -> Any:
        model_file = ensure_hand_landmarker_model(
            self._config.model_path,
            auto_download=self._config.auto_download_model,
        )
        base_options_cls, vision_ns = _resolve_tasks_namespaces(mp_mod)
        hand_landmarker_cls = vision_ns.HandLandmarker
        options_cls = vision_ns.HandLandmarkerOptions
        running_mode = vision_ns.RunningMode.VIDEO
        delegate_enum = getattr(base_options_cls, "Delegate", None)

        def _build(delegate_name: str) -> Any:
            base_kwargs: dict[str, Any] = {"model_asset_path": str(model_file)}
            if delegate_enum is not None:
                base_kwargs["delegate"] = (
                    delegate_enum.GPU if delegate_name == "gpu" else delegate_enum.CPU
                )
            options = options_cls(
                base_options=base_options_cls(**base_kwargs),
                running_mode=running_mode,
                num_hands=self._config.num_hands,
                min_hand_detection_confidence=self._config.min_detection_confidence,
                min_hand_presence_confidence=self._config.min_presence_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
            )
            return hand_landmarker_cls.create_from_options(options)

        if self._config.delegate == "gpu":
            try:
                instance = _build("gpu")
                self._active_delegate = "gpu"
                return instance
            except (RuntimeError, ValueError, OSError):
                pass

        instance = _build("cpu")
        self._active_delegate = "cpu"
        return instance

    def _ensure_ready(self) -> tuple[Any, Any]:
        if self._mp is None:
            self._mp = _load_mediapipe(self._mp_override)
        if self._landmarker is None:
            self._landmarker = self._create_landmarker(self._mp)
        return self._mp, self._landmarker

    def process(self, frame: SensorFrame) -> list[HandObservation]:
        if frame.rgb is None:
            raise HandTrackingError("MediaPipeHandTracker requires SensorFrame.rgb to be present")

        mp_mod, landmarker = self._ensure_ready()

        ts_ms = int(frame.timestamp_ms)
        if self._last_ts_ms is not None and ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        rgb = np.ascontiguousarray(frame.rgb, dtype=np.uint8)
        mp_image = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, ts_ms)

        raw_hands = getattr(result, "hand_landmarks", None) or []
        raw_worlds = getattr(result, "hand_world_landmarks", None) or []
        raw_handedness = getattr(result, "handedness", None) or []

        observations: list[HandObservation] = []
        for idx, hand_lms in enumerate(raw_hands):
            image_points = _convert_landmarks(hand_lms)
            if len(image_points) != LANDMARK_COUNT:
                continue

            world_points: tuple[Point3D, ...] = ()
            if idx < len(raw_worlds) and raw_worlds[idx]:
                converted_world = _convert_landmarks(raw_worlds[idx])
                if len(converted_world) == LANDMARK_COUNT:
                    world_points = converted_world

            handed_entry = raw_handedness[idx] if idx < len(raw_handedness) else None
            handedness, confidence = _parse_handedness(handed_entry)
            observations.append(
                HandObservation(
                    handedness=handedness,
                    landmarks_image=image_points,
                    landmarks_world=world_points,
                    confidence=confidence,
                    timestamp_ms=ts_ms,
                )
            )
        return observations

    def close(self) -> None:
        if self._landmarker is not None:
            close_fn = getattr(self._landmarker, "close", None)
            if callable(close_fn):
                close_fn()
            self._landmarker = None
        if self._mp_override is None:
            self._mp = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
