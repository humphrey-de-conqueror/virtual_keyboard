"""Unit tests for HomeRowCalibrator, TenFingerStrikeDetector, and AirTouchEngine."""

from __future__ import annotations

import math

from virtual_keyboard.hand_tracking.api import (
    FINGER_JOINT_INDICES,
    INDEX_MCP,
    LANDMARK_COUNT,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    WRIST,
    Finger,
    Handedness,
    HandObservation,
    Point3D,
)
from virtual_keyboard.keyboard_layout.api import get_qwerty_layout
from virtual_keyboard.typing_engine.api import (
    AirTouchConfig,
    KeyEventAction,
    TypingConfig,
    TypingModeName,
    create_typing_engine,
)
from virtual_keyboard.typing_engine.entities import HomeRowCalibrator
from virtual_keyboard.word_decoding.api import DecoderConfig, create_word_decoder


def _make_hand(
    handedness: Handedness,
    timestamp_ms: int,
    *,
    palm_x: float | None = None,
    palm_y: float = 0.65,
    palm_scale: float = 0.20,
    flex_deg: dict[Finger, float] | None = None,
    tip_delta_raw: dict[Finger, tuple[float, float]] | None = None,
    tip_drop_y: dict[Finger, float] | None = None,
) -> HandObservation:
    """Build a synthetic 21-landmark hand with controllable palm shift, flexion, and tip offset."""
    if palm_x is None:
        palm_x = 0.72 if handedness == Handedness.LEFT else 0.28
    flex_map = flex_deg or {}
    delta_map = tip_delta_raw or {}
    drop_map = tip_drop_y or {}

    pts = [Point3D(palm_x, palm_y, 0.0) for _ in range(LANDMARK_COUNT)]
    half = palm_scale * 0.5
    pts[WRIST] = Point3D(palm_x, palm_y + half, 0.0)
    # Symmetrical MCP placement keeps palm centroid strictly equal to (palm_x, palm_y - 0.06).
    mcp_x_offsets = {
        INDEX_MCP: -0.04,
        MIDDLE_MCP: -0.015,
        RING_MCP: 0.015,
        PINKY_MCP: 0.04,
    }
    pts[INDEX_MCP] = Point3D(palm_x + mcp_x_offsets[INDEX_MCP], palm_y - half, 0.0)
    pts[MIDDLE_MCP] = Point3D(palm_x + mcp_x_offsets[MIDDLE_MCP], palm_y - half, 0.0)
    pts[RING_MCP] = Point3D(palm_x + mcp_x_offsets[RING_MCP], palm_y - half, 0.0)
    pts[PINKY_MCP] = Point3D(palm_x + mcp_x_offsets[PINKY_MCP], palm_y - half, 0.0)

    seg = 0.05
    thumb_x = palm_x - 0.065 if handedness == Handedness.RIGHT else palm_x + 0.065
    for finger in Finger:
        mcp_i, pip_i, dip_i, tip_i = FINGER_JOINT_INDICES[finger]
        if finger == Finger.THUMB:
            mcp_pt = Point3D(thumb_x, palm_y + 0.01, 0.0)
            pts[mcp_i] = mcp_pt
        else:
            mcp_pt = pts[mcp_i]

        theta = math.radians(flex_map.get(finger, 0.0))
        pip_pt = Point3D(mcp_pt.x, mcp_pt.y - seg, 0.0)
        dip_pt = Point3D(
            pip_pt.x,
            pip_pt.y - seg * math.cos(theta),
            -seg * math.sin(theta),
        )
        dx_raw, dy_raw = delta_map.get(finger, (0.0, 0.0))
        dy_drop = drop_map.get(finger, 0.0)
        tip_pt = Point3D(
            pip_pt.x + dx_raw,
            pip_pt.y - 2.0 * seg * math.cos(theta) + dy_raw + dy_drop,
            -2.0 * seg * math.sin(theta),
        )
        pts[pip_i] = pip_pt
        pts[dip_i] = dip_pt
        pts[tip_i] = tip_pt

    return HandObservation(
        handedness=handedness,
        landmarks_image=tuple(pts),
        confidence=0.96,
        timestamp_ms=timestamp_ms,
    )


def _offset_for_key(
    handedness: Handedness,
    finger: Finger,
    target_char: str,
    *,
    palm_scale: float = 0.20,
) -> tuple[float, float]:
    """Compute raw image tip delta so HomeRowCalibrator projects ``finger`` onto target_char."""
    layout = get_qwerty_layout()
    key = layout.key_by_char(target_char)
    assert key is not None
    home_targets = HomeRowCalibrator._build_home_targets(layout)
    pitch_x, pitch_y = HomeRowCalibrator._compute_key_pitch(layout)
    home_x, home_y = home_targets[(handedness, finger)]
    dx_kbd = key.rect.center_x - home_x
    dy_kbd = key.rect.center_y - home_y
    delta_ox = dx_kbd * 0.25 / pitch_x
    delta_oy = dy_kbd * 0.25 / pitch_y
    # mirror_hud=True negates X between raw image and HUD coordinates.
    return (-delta_ox * palm_scale, delta_oy * palm_scale)


def _make_engine(*, hold_ms: int = 1000, refractory_ms: int = 180):
    layout = get_qwerty_layout()
    dec_cfg = DecoderConfig(backend="fallback")
    decoder = create_word_decoder(dec_cfg, layout=layout)
    cfg = TypingConfig(
        mode=TypingModeName.AIR_TOUCH,
        mirror_hud=True,
        air_touch=AirTouchConfig(
            calibration_hold_ms=hold_ms,
            refractory_ms=refractory_ms,
            drift_alpha=0.05,
        ),
        decoder=dec_cfg,
    )
    return create_typing_engine(cfg, layout=layout, decoder=decoder)


def test_whole_hand_downward_motion_triggers_zero_false_strikes() -> None:
    engine = _make_engine(hold_ms=500)
    # Auto-calibrate with steady hands held for 600 ms.
    assert engine.update([_make_hand(Handedness.LEFT, 0), _make_hand(Handedness.RIGHT, 0)], 0) == []
    assert (
        engine.update([_make_hand(Handedness.LEFT, 600), _make_hand(Handedness.RIGHT, 600)], 600)
        == []
    )
    assert engine.get_visual_state().calibrated is True

    # Translate both entire hands rigidly downward at high velocity across 15 frames.
    events = []
    for idx in range(1, 16):
        ts = 600 + idx * 33
        py = 0.65 + idx * 0.04
        hands = [
            _make_hand(Handedness.LEFT, ts, palm_y=py),
            _make_hand(Handedness.RIGHT, ts, palm_y=py),
        ]
        events.extend(engine.update(hands, ts))

    assert events == []


def test_intentional_finger_strike_and_refractory_window() -> None:
    engine = _make_engine(hold_ms=0, refractory_ms=180)
    engine.update([_make_hand(Handedness.LEFT, 0)], 0)
    assert engine.get_visual_state().calibrated is True

    # Hover slightly above home row at t=50 ms, then strike down onto 'f' at t=100 ms.
    engine.update([_make_hand(Handedness.LEFT, 50, tip_drop_y={Finger.INDEX: -0.020})], 50)

    ev1 = engine.update(
        [
            _make_hand(
                Handedness.LEFT,
                100,
                flex_deg={Finger.INDEX: 24.0},
            )
        ],
        100,
    )
    assert len(ev1) == 1
    assert ev1[0].action == KeyEventAction.CHAR
    assert ev1[0].key_id == "F"
    assert ev1[0].text == "f"

    # Rapid second downward flex inside 180 ms refractory window is rejected.
    ev_locked = engine.update(
        [
            _make_hand(
                Handedness.LEFT,
                160,
                flex_deg={Finger.INDEX: 28.0},
                tip_drop_y={Finger.INDEX: 0.015},
            )
        ],
        160,
    )
    assert ev_locked == []

    # Lift back above home row at t=260 ms, then strike again at t=320 ms (220 ms later).
    engine.update([_make_hand(Handedness.LEFT, 260, tip_drop_y={Finger.INDEX: -0.020})], 260)
    ev2 = engine.update(
        [
            _make_hand(
                Handedness.LEFT,
                320,
                flex_deg={Finger.INDEX: 24.0},
            )
        ],
        320,
    )
    assert len(ev2) == 1
    assert ev2[0].text == "f"


def test_auto_calibration_manual_recalibration_and_idle_drift() -> None:
    engine = _make_engine(hold_ms=1000)
    assert engine.get_visual_state().calibrated is False

    # Still uncalibrated at 400 ms (< 1000 ms).
    engine.update([_make_hand(Handedness.LEFT, 0)], 0)
    engine.update([_make_hand(Handedness.LEFT, 400)], 400)
    assert engine.get_visual_state().calibrated is False
    assert engine.get_visual_state().status_message.startswith("Hold hands steady")

    # Complete steady hold at 1050 ms.
    engine.update([_make_hand(Handedness.LEFT, 1050)], 1050)
    assert engine.get_visual_state().calibrated is True

    # Manual recalibration clears state and recaptures on next frame.
    engine.trigger_calibration()
    assert engine.get_visual_state().calibrated is False
    engine.update([_make_hand(Handedness.LEFT, 1100, palm_y=0.60)], 1100)
    assert engine.get_visual_state().calibrated is True

    # Gentle idle palm drift updates smoothly without false strikes.
    events = []
    for step in range(1, 6):
        ts = 1100 + step * 50
        hand = _make_hand(Handedness.LEFT, ts, palm_y=0.60 + step * 0.002)
        events.extend(engine.update([hand], ts))
    assert events == []
    assert engine.get_visual_state().calibrated is True


def test_noisy_word_typing_space_commit_and_candidate_selection() -> None:
    engine = _make_engine(hold_ms=0, refractory_ms=100)
    t = 0
    engine.update([_make_hand(Handedness.LEFT, t), _make_hand(Handedness.RIGHT, t)], t)
    assert engine.get_visual_state().calibrated is True

    def tap_key(handedness: Handedness, finger: Finger, target_char: str) -> list:
        nonlocal t
        raw_dx, raw_dy = _offset_for_key(handedness, finger, target_char)
        # Compensate the downward tip_drop_y=0.025 (scaled by key pitch) during strike frame.
        # Hover directly above the target key first, then strike down onto it.
        t += 120
        hover_left = (
            _make_hand(Handedness.LEFT, t, tip_delta_raw={finger: (raw_dx, raw_dy - 0.025)})
            if handedness == Handedness.LEFT
            else _make_hand(Handedness.LEFT, t)
        )
        hover_right = (
            _make_hand(Handedness.RIGHT, t, tip_delta_raw={finger: (raw_dx, raw_dy - 0.025)})
            if handedness == Handedness.RIGHT
            else _make_hand(Handedness.RIGHT, t)
        )
        engine.update([hover_left, hover_right], t)

        t += 40
        strike_left = (
            _make_hand(
                Handedness.LEFT,
                t,
                flex_deg={finger: 22.0},
                tip_delta_raw={finger: (raw_dx, raw_dy)},
            )
            if handedness == Handedness.LEFT
            else _make_hand(Handedness.LEFT, t)
        )
        strike_right = (
            _make_hand(
                Handedness.RIGHT,
                t,
                flex_deg={finger: 22.0},
                tip_delta_raw={finger: (raw_dx, raw_dy)},
            )
            if handedness == Handedness.RIGHT
            else _make_hand(Handedness.RIGHT, t)
        )
        return engine.update([strike_left, strike_right], t)

    # Type noisy "h-d-l-l-o" (neighbor slip 'd' instead of 'e').
    raw_events = []
    sequence = (
        (Handedness.RIGHT, Finger.INDEX, "h"),
        (Handedness.LEFT, Finger.MIDDLE, "d"),
        (Handedness.RIGHT, Finger.RING, "l"),
        (Handedness.RIGHT, Finger.RING, "l"),
        (Handedness.RIGHT, Finger.RING, "o"),
    )
    for hand_lbl, finger, ch in sequence:
        ev = tap_key(hand_lbl, finger, ch)
        assert len(ev) == 1 and ev[0].action == KeyEventAction.CHAR
        raw_events.append(ev[0])

    assert "".join(e.text for e in raw_events) == "hdllo"
    assert "hello" in engine.get_visual_state().candidates

    # Thumb strike commits Space with decoded word replacement.
    t += 120
    engine.update([_make_hand(Handedness.LEFT, t), _make_hand(Handedness.RIGHT, t)], t)
    t += 40
    space_ev = engine.update(
        [
            _make_hand(Handedness.LEFT, t),
            _make_hand(
                Handedness.RIGHT,
                t,
                flex_deg={Finger.THUMB: 18.0},
                tip_drop_y={Finger.THUMB: 0.025},
            ),
        ],
        t,
    )
    assert len(space_ev) == 1
    assert space_ev[0].action == KeyEventAction.REPLACE_WORD
    assert space_ev[0].key_id == "SPACE"
    assert space_ev[0].replace_count == 5
    assert space_ev[0].text == "hello "
    assert "hello" in space_ev[0].candidates

    # Post-commit selection swaps the committed word + trailing space if another candidate exists.
    if len(space_ev[0].candidates) > 1:
        alt = space_ev[0].candidates[1]
        swap_ev = engine.select_candidate(1, t + 10)
        assert swap_ev is not None
        assert swap_ev.action == KeyEventAction.REPLACE_WORD
        assert swap_ev.replace_count == len("hello") + 1
        assert swap_ev.text == f"{alt} "

    # Mid-word partial completion + select_candidate(0): type "keyb" -> "keyboard ".
    for hand_lbl, finger, ch in (
        (Handedness.RIGHT, Finger.MIDDLE, "k"),
        (Handedness.LEFT, Finger.MIDDLE, "e"),
        (Handedness.RIGHT, Finger.INDEX, "y"),
        (Handedness.LEFT, Finger.INDEX, "b"),
    ):
        ev = tap_key(hand_lbl, finger, ch)
        assert len(ev) == 1 and ev[0].action == KeyEventAction.CHAR

    mid_cands = engine.get_visual_state().candidates
    assert mid_cands and mid_cands[0] == "keyboard"
    pick_ev = engine.select_candidate(0, t + 20)
    assert pick_ev is not None
    assert pick_ev.action == KeyEventAction.REPLACE_WORD
    assert pick_ev.replace_count == 4
    assert pick_ev.text == "keyboard "
