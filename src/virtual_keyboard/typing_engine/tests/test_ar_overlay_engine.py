"""Unit tests for Phase 1 AROverlayEngine pinch, dwell, mirroring, Shift, and dual-hand behavior."""

from __future__ import annotations

import pytest

from virtual_keyboard.hand_tracking.api import (
    INDEX_TIP,
    LANDMARK_COUNT,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
    Handedness,
    HandObservation,
    Point3D,
)
from virtual_keyboard.keyboard_layout.api import (
    KeyboardLayout,
    get_qwerty_layout,
    project_to_frame,
)
from virtual_keyboard.typing_engine.api import (
    KeyEventAction,
    TriggerMode,
    TypingConfig,
    TypingModeName,
    create_typing_engine,
)


def _key_frame_center(layout: KeyboardLayout, key_id: str) -> tuple[float, float]:
    key = layout.key_by_id(key_id)
    assert key is not None, f"Missing key '{key_id}' in layout"
    return project_to_frame(key.rect.center_x, key.rect.center_y, layout.default_hud_rect)


def _make_hand_at_hud(
    handedness: Handedness,
    hud_x: float,
    hud_y: float,
    timestamp_ms: int,
    *,
    pinch_ratio: float = 0.6,
    palm_scale: float = 0.2,
    mirror_hud: bool = True,
) -> HandObservation:
    raw_x = 1.0 - hud_x if mirror_hud else hud_x
    raw_y = hud_y
    pts = [Point3D(raw_x, raw_y, 0.0) for _ in range(LANDMARK_COUNT)]
    pts[WRIST] = Point3D(raw_x, raw_y + palm_scale, 0.0)
    pts[MIDDLE_MCP] = Point3D(raw_x, raw_y, 0.0)
    pts[INDEX_TIP] = Point3D(raw_x, raw_y, 0.0)
    pts[THUMB_TIP] = Point3D(raw_x + pinch_ratio * palm_scale, raw_y, 0.0)
    return HandObservation(
        handedness=handedness,
        landmarks_image=tuple(pts),
        confidence=0.98,
        timestamp_ms=timestamp_ms,
    )


def test_unflipped_to_mirrored_x_projection() -> None:
    layout = get_qwerty_layout()
    ax, ay = _key_frame_center(layout, "A")
    lx, ly = _key_frame_center(layout, "L")

    engine = create_typing_engine(TypingConfig(mirror_hud=True, pinch_debounce_frames=1))
    # Raw X is unflipped (1.0 - hud_x), so mirroring maps it back onto A (left) and L (right).
    events = engine.update(
        [
            _make_hand_at_hud(Handedness.LEFT, ax, ay, 0, pinch_ratio=0.2, mirror_hud=True),
            _make_hand_at_hud(Handedness.RIGHT, lx, ly, 0, pinch_ratio=0.2, mirror_hud=True),
        ],
        timestamp_ms=0,
    )
    assert [(e.key_id, e.text, e.handedness) for e in events] == [
        ("A", "a", Handedness.LEFT),
        ("L", "l", Handedness.RIGHT),
    ]

    # When mirror_hud=False, raw X is projected directly without flipping.
    engine_raw = create_typing_engine(TypingConfig(mirror_hud=False, pinch_debounce_frames=1))
    events_raw = engine_raw.update(
        [_make_hand_at_hud(Handedness.LEFT, ax, ay, 0, pinch_ratio=0.2, mirror_hud=False)],
        timestamp_ms=0,
    )
    assert [e.key_id for e in events_raw] == ["A"]


@pytest.mark.parametrize("palm_scale", [0.08, 0.30])
def test_scale_invariant_pinch_detection(palm_scale: float) -> None:
    layout = get_qwerty_layout()
    fx, fy = _key_frame_center(layout, "F")
    engine = create_typing_engine(TypingConfig(pinch_debounce_frames=2))

    # First frame below threshold debounces (0 events); second fires exactly once.
    e1 = engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 0, pinch_ratio=0.22, palm_scale=palm_scale)],
        timestamp_ms=0,
    )
    e2 = engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 33, pinch_ratio=0.22, palm_scale=palm_scale)],
        timestamp_ms=33,
    )
    assert e1 == []
    assert len(e2) == 1 and e2[0].key_id == "F" and e2[0].text == "f"


def test_debounce_rejects_single_frame_spike() -> None:
    layout = get_qwerty_layout()
    fx, fy = _key_frame_center(layout, "F")
    engine = create_typing_engine(TypingConfig(pinch_debounce_frames=2))

    assert engine.update([_make_hand_at_hud(Handedness.LEFT, fx, fy, 0, pinch_ratio=0.2)], 0) == []
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 33, pinch_ratio=0.6)], 33
    ) == []
    # Two consecutive frames trigger cleanly.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 66, pinch_ratio=0.2)], 66
    ) == []
    ev = engine.update([_make_hand_at_hud(Handedness.LEFT, fx, fy, 99, pinch_ratio=0.2)], 99)
    assert [e.key_id for e in ev] == ["F"]


def test_pinch_hysteresis_and_cooldown() -> None:
    layout = get_qwerty_layout()
    fx, fy = _key_frame_center(layout, "F")
    engine = create_typing_engine(
        TypingConfig(
            pinch_press_ratio=0.28,
            pinch_release_ratio=0.38,
            pinch_debounce_frames=1,
            key_cooldown_ms=220,
        )
    )

    ev0 = engine.update([_make_hand_at_hud(Handedness.LEFT, fx, fy, 0, pinch_ratio=0.22)], 0)
    assert len(ev0) == 1
    assert engine.get_visual_state().cursors[0].is_pinching is True

    # Staying inside hysteresis band (0.33 between 0.28 and 0.38) stays latched.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 50, pinch_ratio=0.33)], 50
    ) == []
    assert engine.get_visual_state().cursors[0].is_pinching is True

    # Dipping back below press threshold without releasing does not re-fire.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 80, pinch_ratio=0.20)], 80
    ) == []

    # Release past 0.38 unlocks trigger, but re-pinch before cooldown (220 ms) is suppressed.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 100, pinch_ratio=0.45)], 100
    ) == []
    assert engine.get_visual_state().cursors[0].is_pinching is False
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 150, pinch_ratio=0.20)], 150
    ) == []

    # Release and re-pinch once cooldown elapses succeeds.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 200, pinch_ratio=0.45)], 200
    ) == []
    ev_next = engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 250, pinch_ratio=0.20)], 250
    )
    assert [e.key_id for e in ev_next] == ["F"]


def test_empty_space_pinch_does_not_slide_in_trigger() -> None:
    layout = get_qwerty_layout()
    fx, fy = _key_frame_center(layout, "F")
    engine = create_typing_engine(TypingConfig(pinch_debounce_frames=1))

    # Pinch outside the keyboard first.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, 0.01, 0.01, 0, pinch_ratio=0.2)], 0
    ) == []
    # Slide onto F while still pinching — must NOT fire.
    assert engine.update(
        [_make_hand_at_hud(Handedness.LEFT, fx, fy, 50, pinch_ratio=0.2)], 50
    ) == []


def test_one_shot_shift_and_shifted_digit() -> None:
    layout = get_qwerty_layout()
    sx, sy = _key_frame_center(layout, "SHIFT")
    ax, ay = _key_frame_center(layout, "A")
    dx, dy = _key_frame_center(layout, "1")

    engine = create_typing_engine(TypingConfig(pinch_debounce_frames=1, key_cooldown_ms=100))

    # Press SHIFT -> A -> A
    ev_shift = engine.update([_make_hand_at_hud(Handedness.LEFT, sx, sy, 0, pinch_ratio=0.2)], 0)
    assert ev_shift[0].action == KeyEventAction.SHIFT
    assert engine.get_visual_state().shift_active is True

    engine.update([_make_hand_at_hud(Handedness.LEFT, ax, ay, 50, pinch_ratio=0.6)], 50)
    ev_upper = engine.update(
        [_make_hand_at_hud(Handedness.LEFT, ax, ay, 120, pinch_ratio=0.2)], 120
    )
    assert ev_upper[0].text == "A"
    assert engine.get_visual_state().shift_active is False

    engine.update([_make_hand_at_hud(Handedness.LEFT, ax, ay, 180, pinch_ratio=0.6)], 180)
    ev_lower = engine.update(
        [_make_hand_at_hud(Handedness.LEFT, ax, ay, 250, pinch_ratio=0.2)], 250
    )
    assert ev_lower[0].text == "a"

    # Press SHIFT -> 1 produces '!'
    engine.update([_make_hand_at_hud(Handedness.LEFT, sx, sy, 300, pinch_ratio=0.6)], 300)
    engine.update([_make_hand_at_hud(Handedness.LEFT, sx, sy, 350, pinch_ratio=0.2)], 350)
    engine.update([_make_hand_at_hud(Handedness.LEFT, dx, dy, 400, pinch_ratio=0.6)], 400)
    ev_bang = engine.update([_make_hand_at_hud(Handedness.LEFT, dx, dy, 450, pinch_ratio=0.2)], 450)
    assert ev_bang[0].text == "!"


def test_dwell_mode_progress_trigger_reset_and_flash() -> None:
    layout = get_qwerty_layout()
    hx, hy = _key_frame_center(layout, "H")
    engine = create_typing_engine(
        TypingConfig(
            mode=TypingModeName.AR_OVERLAY,
            trigger=TriggerMode.PINCH,
            dwell_ms=500,
            key_cooldown_ms=200,
            press_flash_ms=150,
        )
    )
    engine.set_trigger(TriggerMode.DWELL)

    assert engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 0)], 0) == []
    assert engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 250)], 250) == []
    mid_state = engine.get_visual_state()
    assert mid_state.trigger == TriggerMode.DWELL
    assert mid_state.cursors[0].dwell_progress == pytest.approx(0.5)

    ev_fire = engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 500)], 500)
    assert [(e.key_id, e.text) for e in ev_fire] == [("H", "h")]
    assert "H" in engine.get_visual_state().pressed_key_ids

    # Holding on same key does not repeat-spam.
    assert engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 900)], 900) == []
    # Flash clears after press_flash_ms (150 ms).
    assert "H" not in engine.get_visual_state().pressed_key_ids

    # Leave key and re-enter -> triggers cleanly again after dwell_ms.
    assert engine.update([_make_hand_at_hud(Handedness.RIGHT, 0.01, 0.01, 950)], 950) == []
    assert engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 1000)], 1000) == []
    ev_again = engine.update([_make_hand_at_hud(Handedness.RIGHT, hx, hy, 1500)], 1500)
    assert [e.key_id for e in ev_again] == ["H"]

    engine.reset()
    assert engine.get_visual_state().cursors == ()
    assert engine.get_visual_state().pressed_key_ids == ()
