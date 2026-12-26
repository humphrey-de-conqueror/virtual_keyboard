"""Pure domain entities for keyboard layout geometry."""

from virtual_keyboard.keyboard_layout.entities.geometry import (
    hit_test,
    nearest_keys,
    project_to_frame,
    project_to_keyboard,
)
from virtual_keyboard.keyboard_layout.entities.qwerty import (
    DEFAULT_HUD_RECT,
    build_qwerty_layout,
)

__all__ = [
    "DEFAULT_HUD_RECT",
    "build_qwerty_layout",
    "hit_test",
    "nearest_keys",
    "project_to_frame",
    "project_to_keyboard",
]
