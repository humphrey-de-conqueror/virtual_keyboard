"""Projection, hit-testing with hover hysteresis, and nearest-key spatial queries."""

from __future__ import annotations

import math

from virtual_keyboard.keyboard_layout.api.contracts import (
    KeyboardLayout,
    KeyHit,
    Rect,
)


def project_to_keyboard(frame_x: float, frame_y: float, hud_rect: Rect) -> tuple[float, float]:
    """Map normalized frame coordinates into keyboard-local coordinates."""
    return (
        (frame_x - hud_rect.x) / hud_rect.width,
        (frame_y - hud_rect.y) / hud_rect.height,
    )


def project_to_frame(kbd_x: float, kbd_y: float, hud_rect: Rect) -> tuple[float, float]:
    """Map normalized keyboard-local coordinates into frame coordinates."""
    return (
        hud_rect.x + kbd_x * hud_rect.width,
        hud_rect.y + kbd_y * hud_rect.height,
    )


def hit_test(
    layout: KeyboardLayout,
    x: float,
    y: float,
    *,
    previous_key_id: str | None = None,
    hysteresis_margin: float = 0.012,
) -> KeyHit | None:
    """Resolve the key under keyboard-local ``(x, y)`` with optional sticky hysteresis."""
    if hysteresis_margin < 0.0:
        raise ValueError(f"hysteresis_margin must be >= 0, got {hysteresis_margin}")

    if previous_key_id is not None:
        prev = layout.key_by_id(previous_key_id)
        if prev is not None:
            dist = math.hypot(x - prev.rect.center_x, y - prev.rect.center_y)
            if prev.rect.contains(x, y, margin=0.0):
                return KeyHit(key=prev, distance=dist, sticky=False)
            if hysteresis_margin > 0.0 and prev.rect.contains(x, y, margin=hysteresis_margin):
                return KeyHit(key=prev, distance=dist, sticky=True)

    for key in layout.keys:
        if key.rect.contains(x, y, margin=0.0):
            dist = math.hypot(x - key.rect.center_x, y - key.rect.center_y)
            return KeyHit(key=key, distance=dist, sticky=False)

    return None


def nearest_keys(
    layout: KeyboardLayout,
    x: float,
    y: float,
    *,
    k: int = 3,
    alpha_only: bool = False,
) -> list[KeyHit]:
    """Return the ``k`` nearest keys to keyboard-local ``(x, y)`` by Euclidean center distance."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    candidates = layout.alpha_keys() if alpha_only else layout.keys
    ranked = sorted(
        (
            (math.hypot(x - key.rect.center_x, y - key.rect.center_y), key.key_id, key)
            for key in candidates
        ),
        key=lambda item: (item[0], item[1]),
    )
    return [KeyHit(key=key, distance=dist, sticky=False) for dist, _, key in ranked[:k]]
