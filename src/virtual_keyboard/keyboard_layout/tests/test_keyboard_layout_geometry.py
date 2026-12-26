"""Unit tests for QWERTY bounds, non-overlap, projection, hysteresis, and nearest-key queries."""

from __future__ import annotations

import pytest

from virtual_keyboard.keyboard_layout.api import (
    ExpectedFinger,
    ExpectedHand,
    get_qwerty_layout,
    hit_test,
    nearest_keys,
    project_to_frame,
    project_to_keyboard,
)


def test_all_keys_in_bounds_and_non_overlapping() -> None:
    layout = get_qwerty_layout()
    keys = layout.keys

    for key in keys:
        r = key.rect
        assert 0.0 <= r.x < r.x2 <= 1.0
        assert 0.0 <= r.y < r.y2 <= 1.0

    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1 :]:
            assert not key_a.rect.overlaps(key_b.rect), (
                f"Keys {key_a.key_id} and {key_b.key_id} overlap: {key_a.rect} vs {key_b.rect}"
            )


def test_projection_round_trip() -> None:
    hud = get_qwerty_layout().default_hud_rect
    for kbd_x, kbd_y in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.23, 0.77)):
        fx, fy = project_to_frame(kbd_x, kbd_y, hud)
        rx, ry = project_to_keyboard(fx, fy, hud)
        assert rx == pytest.approx(kbd_x)
        assert ry == pytest.approx(kbd_y)


def test_hit_test_exact_and_hysteresis() -> None:
    layout = get_qwerty_layout()
    for key in layout.keys:
        hit = hit_test(layout, key.rect.center_x, key.rect.center_y)
        assert hit is not None
        assert hit.key.key_id == key.key_id
        assert hit.distance == pytest.approx(0.0)
        assert hit.sticky is False

    assert hit_test(layout, -0.2, 0.5) is None
    assert hit_test(layout, 1.2, 0.5) is None

    f_key = layout.key_by_id("F")
    g_key = layout.key_by_id("G")
    assert f_key is not None and g_key is not None

    # Inside hysteresis margin past F's right edge stays sticky on F.
    edge_x = f_key.rect.x2 + 0.004
    edge_y = f_key.rect.center_y
    sticky_hit = hit_test(layout, edge_x, edge_y, previous_key_id="F", hysteresis_margin=0.01)
    assert sticky_hit is not None
    assert sticky_hit.key.key_id == "F"
    assert sticky_hit.sticky is True

    # Moving onto G past F's hysteresis margin switches cleanly to G.
    g_hit = hit_test(
        layout,
        g_key.rect.center_x,
        g_key.rect.center_y,
        previous_key_id="F",
        hysteresis_margin=0.01,
    )
    assert g_hit is not None
    assert g_hit.key.key_id == "G"
    assert g_hit.sticky is False

    with pytest.raises(ValueError, match="hysteresis_margin"):
        hit_test(layout, 0.5, 0.5, hysteresis_margin=-0.01)


def test_expected_touch_typing_finger_assignments() -> None:
    layout = get_qwerty_layout()
    expected = {
        "A": (ExpectedHand.LEFT, ExpectedFinger.PINKY),
        "S": (ExpectedHand.LEFT, ExpectedFinger.RING),
        "D": (ExpectedHand.LEFT, ExpectedFinger.MIDDLE),
        "F": (ExpectedHand.LEFT, ExpectedFinger.INDEX),
        "G": (ExpectedHand.LEFT, ExpectedFinger.INDEX),
        "H": (ExpectedHand.RIGHT, ExpectedFinger.INDEX),
        "J": (ExpectedHand.RIGHT, ExpectedFinger.INDEX),
        "K": (ExpectedHand.RIGHT, ExpectedFinger.MIDDLE),
        "L": (ExpectedHand.RIGHT, ExpectedFinger.RING),
        "SPACE": (ExpectedHand.EITHER, ExpectedFinger.THUMB),
    }
    for key_id, (hand, finger) in expected.items():
        key = layout.key_by_id(key_id)
        assert key is not None
        assert key.expected_hand == hand
        assert key.expected_finger == finger


def test_nearest_keys_ranking_and_alpha_filter() -> None:
    layout = get_qwerty_layout()
    f_key = layout.key_by_id("F")
    assert f_key is not None

    top = nearest_keys(layout, f_key.rect.center_x, f_key.rect.center_y, k=6, alpha_only=True)
    assert len(top) == 6
    assert top[0].key.key_id == "F"
    assert top[0].distance == pytest.approx(0.0)
    neighbor_ids = {hit.key.key_id for hit in top[1:]}
    assert {"D", "G", "R"}.issubset(neighbor_ids)
    assert all(hit.key.is_alpha for hit in top)

    with pytest.raises(ValueError, match="k must be >= 1"):
        nearest_keys(layout, 0.5, 0.5, k=0)
