"""Public query surface for the keyboard_layout domain."""

from __future__ import annotations

from functools import lru_cache

from virtual_keyboard.keyboard_layout.api.contracts import KeyboardLayout
from virtual_keyboard.keyboard_layout.entities import (
    build_qwerty_layout,
    hit_test,
    nearest_keys,
    project_to_frame,
    project_to_keyboard,
)


@lru_cache(maxsize=1)
def get_qwerty_layout() -> KeyboardLayout:
    """Return the cached immutable canonical QWERTY ``KeyboardLayout``."""
    return build_qwerty_layout()


__all__ = [
    "get_qwerty_layout",
    "hit_test",
    "nearest_keys",
    "project_to_frame",
    "project_to_keyboard",
]
