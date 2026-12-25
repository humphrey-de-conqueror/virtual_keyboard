"""Public contracts and immutable DTOs for the keyboard_layout domain."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

_EPS = 1e-9


class KeyAction(str, Enum):
    """Logical action associated with a virtual key."""

    CHAR = "char"
    SPACE = "space"
    BACKSPACE = "backspace"
    ENTER = "enter"
    SHIFT = "shift"
    CLEAR = "clear"
    MODE_TOGGLE = "mode_toggle"


class ExpectedHand(str, Enum):
    """Standard touch-typing hand assignment for a key."""

    LEFT = "left"
    RIGHT = "right"
    EITHER = "either"


class ExpectedFinger(str, Enum):
    """Standard touch-typing finger assignment for a key."""

    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    PINKY = "pinky"
    ANY = "any"


@dataclass(frozen=True)
class Rect:
    """Normalized rectangle strictly inside ``[0.0, 1.0] x [0.0, 1.0]``."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width <= 0.0:
            raise ValueError(f"Rect.width must be > 0, got {self.width}")
        if self.height <= 0.0:
            raise ValueError(f"Rect.height must be > 0, got {self.height}")
        if not (0.0 <= self.x <= 1.0):
            raise ValueError(f"Rect.x must be in [0.0, 1.0], got {self.x}")
        if not (0.0 <= self.y <= 1.0):
            raise ValueError(f"Rect.y must be in [0.0, 1.0], got {self.y}")
        if self.x + self.width > 1.0 + _EPS:
            raise ValueError(f"Rect exceeds x=1.0 boundary (x + width = {self.x + self.width})")
        if self.y + self.height > 1.0 + _EPS:
            raise ValueError(f"Rect exceeds y=1.0 boundary (y + height = {self.y + self.height})")

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.height * 0.5

    @property
    def center(self) -> tuple[float, float]:
        return (self.center_x, self.center_y)

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        if margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        return (
            (self.x - margin) <= px <= (self.x2 + margin)
            and (self.y - margin) <= py <= (self.y2 + margin)
        )

    def overlaps(self, other: Rect, eps: float = _EPS) -> bool:
        return (
            self.x < other.x2 - eps
            and self.x2 > other.x + eps
            and self.y < other.y2 - eps
            and self.y2 > other.y + eps
        )


@dataclass(frozen=True)
class KeySpec:
    """Geometry and semantic metadata for a single key on a virtual layout."""

    key_id: str
    label: str
    shift_label: str
    char: str
    shift_char: str
    rect: Rect
    row: int
    col: int
    action: KeyAction = KeyAction.CHAR
    expected_hand: ExpectedHand = ExpectedHand.EITHER
    expected_finger: ExpectedFinger = ExpectedFinger.ANY
    is_alpha: bool = False

    def __post_init__(self) -> None:
        if not self.key_id:
            raise ValueError("KeySpec.key_id must be a non-empty string")
        if self.row < 0:
            raise ValueError(f"KeySpec.row must be >= 0, got {self.row}")
        if self.col < 0:
            raise ValueError(f"KeySpec.col must be >= 0, got {self.col}")


@dataclass(frozen=True)
class KeyHit:
    """Result of a hit-test or nearest-key query."""

    key: KeySpec
    distance: float
    sticky: bool = False

    def __post_init__(self) -> None:
        if self.distance < 0.0:
            raise ValueError(f"KeyHit.distance must be >= 0, got {self.distance}")


@dataclass(frozen=True)
class KeyboardLayout:
    """Immutable collection of non-overlapping ``KeySpec`` entries."""

    name: str
    keys: tuple[KeySpec, ...]
    default_hud_rect: Rect

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("KeyboardLayout.name must be a non-empty string")
        if not self.keys:
            raise ValueError("KeyboardLayout.keys must not be empty")
        seen: set[str] = set()
        for key in self.keys:
            if key.key_id in seen:
                raise ValueError(f"Duplicate key_id '{key.key_id}' in layout '{self.name}'")
            seen.add(key.key_id)

    def key_by_id(self, key_id: str) -> KeySpec | None:
        for key in self.keys:
            if key.key_id == key_id:
                return key
        return None

    def key_by_char(self, ch: str) -> KeySpec | None:
        if not ch:
            return None
        target = ch.lower()
        for key in self.keys:
            if key.char.lower() == target or key.shift_char.lower() == target:
                return key
        return None

    def alpha_keys(self) -> tuple[KeySpec, ...]:
        return tuple(key for key in self.keys if key.is_alpha)
