"""Public contracts, landmark constants, DTOs, and protocols for hand_tracking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from virtual_keyboard.sensing.api import SensorFrame

LANDMARK_COUNT = 21

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (WRIST, THUMB_CMC),
    (THUMB_CMC, THUMB_MCP),
    (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP),
    (INDEX_MCP, INDEX_PIP),
    (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP),
    (MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP),
    (RING_MCP, RING_PIP),
    (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP),
    (PINKY_MCP, PINKY_PIP),
    (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP),
    (MIDDLE_MCP, RING_MCP),
    (RING_MCP, PINKY_MCP),
)


class Handedness(str, Enum):
    """Anatomical hand label produced on an unflipped camera frame."""

    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


class Finger(str, Enum):
    """Canonical finger identifiers."""

    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    PINKY = "pinky"


FINGERTIP_INDICES: dict[Finger, int] = {
    Finger.THUMB: THUMB_TIP,
    Finger.INDEX: INDEX_TIP,
    Finger.MIDDLE: MIDDLE_TIP,
    Finger.RING: RING_TIP,
    Finger.PINKY: PINKY_TIP,
}

FINGER_JOINT_INDICES: dict[Finger, tuple[int, int, int, int]] = {
    Finger.THUMB: (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    Finger.INDEX: (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    Finger.MIDDLE: (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    Finger.RING: (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    Finger.PINKY: (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}


class HandTrackingError(RuntimeError):
    """Base error raised by hand tracking components."""


class HandTrackerUnavailableError(HandTrackingError):
    """Raised when a hand tracker SDK, delegate, or model file is unavailable."""


@dataclass(frozen=True)
class Point3D:
    """Normalized image-space or metric world-space 3D coordinate."""

    x: float
    y: float
    z: float = 0.0

    def distance_2d(self, other: Point3D) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance_3d(self, other: Point3D) -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )

    def mirrored_x(self) -> Point3D:
        """Mirror X for display onto a horizontally flipped HUD."""
        return Point3D(1.0 - self.x, self.y, self.z)


@dataclass(frozen=True)
class HandObservation:
    """Immutable 21-landmark hand observation independent of any tracking SDK."""

    handedness: Handedness
    landmarks_image: tuple[Point3D, ...]
    landmarks_world: tuple[Point3D, ...] = ()
    confidence: float = 1.0
    timestamp_ms: int = 0

    def __post_init__(self) -> None:
        if len(self.landmarks_image) != LANDMARK_COUNT:
            raise ValueError(
                f"landmarks_image must contain {LANDMARK_COUNT} points, "
                f"got {len(self.landmarks_image)}"
            )
        if len(self.landmarks_world) not in (0, LANDMARK_COUNT):
            raise ValueError(
                f"landmarks_world must be empty or contain {LANDMARK_COUNT} points, "
                f"got {len(self.landmarks_world)}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")
        if self.timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {self.timestamp_ms}")

    def fingertip(self, finger: Finger) -> Point3D:
        return self.landmarks_image[FINGERTIP_INDICES[finger]]

    def palm_scale(self) -> float:
        """2D distance from wrist to middle-finger MCP for scale-invariant gestures."""
        return self.landmarks_image[WRIST].distance_2d(self.landmarks_image[MIDDLE_MCP])


@dataclass(frozen=True)
class TrackerConfig:
    """Typed configuration aligned with ``[tracking]`` in ``config.example.toml``."""

    backend: str = "mediapipe"
    num_hands: int = 2
    delegate: str = "cpu"
    model_path: str = ""
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    auto_download_model: bool = True

    def __post_init__(self) -> None:
        if self.num_hands < 1:
            raise ValueError(f"num_hands must be >= 1, got {self.num_hands}")
        delegate_norm = self.delegate.strip().lower()
        if delegate_norm not in {"cpu", "gpu"}:
            raise ValueError(f"delegate must be 'cpu' or 'gpu', got '{self.delegate}'")
        object.__setattr__(self, "delegate", delegate_norm)
        for field_name in (
            "min_detection_confidence",
            "min_presence_confidence",
            "min_tracking_confidence",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be in [0.0, 1.0], got {value}")


@dataclass(frozen=True)
class FilterConfig:
    """Typed configuration aligned with ``[filter]`` in ``config.example.toml``."""

    min_cutoff: float = 1.5
    beta: float = 0.02
    d_cutoff: float = 1.0
    lost_reset_ms: int = 300
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be > 0, got {self.min_cutoff}")
        if self.beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {self.beta}")
        if self.d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be > 0, got {self.d_cutoff}")
        if self.lost_reset_ms < 0:
            raise ValueError(f"lost_reset_ms must be >= 0, got {self.lost_reset_ms}")


@runtime_checkable
class HandTracker(Protocol):
    """Pluggable hand tracker contract consuming ``SensorFrame`` objects."""

    def process(self, frame: SensorFrame) -> list[HandObservation]: ...

    def close(self) -> None: ...

    def __enter__(self) -> HandTracker: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


@runtime_checkable
class HandSmootherProtocol(Protocol):
    """Temporal smoothing contract for sequences of ``HandObservation``."""

    def smooth(
        self, hands: Sequence[HandObservation], timestamp_ms: int
    ) -> list[HandObservation]: ...

    def reset(self) -> None: ...
