"""Public API surface for the keyboard_layout domain."""

from virtual_keyboard.keyboard_layout.api.contracts import (
    ExpectedFinger,
    ExpectedHand,
    KeyAction,
    KeyboardLayout,
    KeyHit,
    KeySpec,
    Rect,
)
from virtual_keyboard.keyboard_layout.api.queries import (
    get_qwerty_layout,
    hit_test,
    nearest_keys,
    project_to_frame,
    project_to_keyboard,
)

__all__ = [
    "ExpectedFinger",
    "ExpectedHand",
    "KeyAction",
    "KeyHit",
    "KeySpec",
    "KeyboardLayout",
    "Rect",
    "get_qwerty_layout",
    "hit_test",
    "nearest_keys",
    "project_to_frame",
    "project_to_keyboard",
]
