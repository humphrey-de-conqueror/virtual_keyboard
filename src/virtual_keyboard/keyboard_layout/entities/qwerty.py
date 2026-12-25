"""Normalized QWERTY virtual keyboard geometry and touch-typing finger assignments."""

from __future__ import annotations

from dataclasses import dataclass

from virtual_keyboard.keyboard_layout.api.contracts import (
    ExpectedFinger,
    ExpectedHand,
    KeyAction,
    KeyboardLayout,
    KeySpec,
    Rect,
)

DEFAULT_HUD_RECT = Rect(x=0.05, y=0.42, width=0.90, height=0.52)

_PAD_X = 0.01
_PAD_Y = 0.015
_GAP_X = 0.008
_GAP_Y = 0.014


@dataclass(frozen=True)
class _KeyDef:
    key_id: str
    label: str
    shift_label: str
    char: str
    shift_char: str
    weight: float
    action: KeyAction
    hand: ExpectedHand
    finger: ExpectedFinger
    is_alpha: bool = False


def _char_key(
    key_id: str,
    lower: str,
    upper: str,
    hand: ExpectedHand,
    finger: ExpectedFinger,
    *,
    is_alpha: bool = False,
    weight: float = 1.0,
) -> _KeyDef:
    return _KeyDef(
        key_id=key_id,
        label=upper if is_alpha else lower,
        shift_label=upper,
        char=lower,
        shift_char=upper,
        weight=weight,
        action=KeyAction.CHAR,
        hand=hand,
        finger=finger,
        is_alpha=is_alpha,
    )


_L = ExpectedHand.LEFT
_R = ExpectedHand.RIGHT
_E = ExpectedHand.EITHER

_PINKY = ExpectedFinger.PINKY
_RING = ExpectedFinger.RING
_MIDDLE = ExpectedFinger.MIDDLE
_INDEX = ExpectedFinger.INDEX
_THUMB = ExpectedFinger.THUMB

_ROWS: tuple[tuple[float, tuple[_KeyDef, ...]], ...] = (
    # Row 0: number row + backspace (11 keys)
    (
        _PAD_X,
        (
            _char_key("1", "1", "!", _L, _PINKY),
            _char_key("2", "2", "@", _L, _RING),
            _char_key("3", "3", "#", _L, _MIDDLE),
            _char_key("4", "4", "$", _L, _INDEX),
            _char_key("5", "5", "%", _L, _INDEX),
            _char_key("6", "6", "^", _R, _INDEX),
            _char_key("7", "7", "&", _R, _INDEX),
            _char_key("8", "8", "*", _R, _MIDDLE),
            _char_key("9", "9", "(", _R, _RING),
            _char_key("0", "0", ")", _R, _PINKY),
            _KeyDef("BACKSPACE", "BKSP", "BKSP", "", "", 1.5, KeyAction.BACKSPACE, _R, _PINKY),
        ),
    ),
    # Row 1: top alpha row (10 keys, staggered right)
    (
        _PAD_X + 0.02,
        (
            _char_key("Q", "q", "Q", _L, _PINKY, is_alpha=True),
            _char_key("W", "w", "W", _L, _RING, is_alpha=True),
            _char_key("E", "e", "E", _L, _MIDDLE, is_alpha=True),
            _char_key("R", "r", "R", _L, _INDEX, is_alpha=True),
            _char_key("T", "t", "T", _L, _INDEX, is_alpha=True),
            _char_key("Y", "y", "Y", _R, _INDEX, is_alpha=True),
            _char_key("U", "u", "U", _R, _INDEX, is_alpha=True),
            _char_key("I", "i", "I", _R, _MIDDLE, is_alpha=True),
            _char_key("O", "o", "O", _R, _RING, is_alpha=True),
            _char_key("P", "p", "P", _R, _PINKY, is_alpha=True),
        ),
    ),
    # Row 2: home row + enter (10 keys, staggered further right)
    (
        _PAD_X + 0.035,
        (
            _char_key("A", "a", "A", _L, _PINKY, is_alpha=True),
            _char_key("S", "s", "S", _L, _RING, is_alpha=True),
            _char_key("D", "d", "D", _L, _MIDDLE, is_alpha=True),
            _char_key("F", "f", "F", _L, _INDEX, is_alpha=True),
            _char_key("G", "g", "G", _L, _INDEX, is_alpha=True),
            _char_key("H", "h", "H", _R, _INDEX, is_alpha=True),
            _char_key("J", "j", "J", _R, _INDEX, is_alpha=True),
            _char_key("K", "k", "K", _R, _MIDDLE, is_alpha=True),
            _char_key("L", "l", "L", _R, _RING, is_alpha=True),
            _KeyDef("ENTER", "ENTER", "ENTER", "\n", "\n", 1.5, KeyAction.ENTER, _R, _PINKY),
        ),
    ),
    # Row 3: shift + bottom alpha row + comma/period (10 keys)
    (
        _PAD_X,
        (
            _KeyDef("SHIFT", "SHIFT", "SHIFT", "", "", 1.4, KeyAction.SHIFT, _L, _PINKY),
            _char_key("Z", "z", "Z", _L, _PINKY, is_alpha=True),
            _char_key("X", "x", "X", _L, _RING, is_alpha=True),
            _char_key("C", "c", "C", _L, _MIDDLE, is_alpha=True),
            _char_key("V", "v", "V", _L, _INDEX, is_alpha=True),
            _char_key("B", "b", "B", _L, _INDEX, is_alpha=True),
            _char_key("N", "n", "N", _R, _INDEX, is_alpha=True),
            _char_key("M", "m", "M", _R, _INDEX, is_alpha=True),
            _char_key("COMMA", ",", "<", _R, _MIDDLE),
            _char_key("PERIOD", ".", ">", _R, _RING),
        ),
    ),
    # Row 4: action row (3 keys)
    (
        _PAD_X,
        (
            _KeyDef("MODE", "MODE", "MODE", "", "", 1.8, KeyAction.MODE_TOGGLE, _L, _PINKY),
            _KeyDef("SPACE", "SPACE", "SPACE", " ", " ", 6.0, KeyAction.SPACE, _E, _THUMB),
            _KeyDef("CLEAR", "CLEAR", "CLEAR", "", "", 1.8, KeyAction.CLEAR, _R, _PINKY),
        ),
    ),
)


def build_qwerty_layout() -> KeyboardLayout:
    """Build the canonical 44-key normalized QWERTY layout."""
    num_rows = len(_ROWS)
    usable_height = 1.0 - 2.0 * _PAD_Y - _GAP_Y * (num_rows - 1)
    row_height = usable_height / num_rows

    specs: list[KeySpec] = []
    for row_idx, (left_pad, defs) in enumerate(_ROWS):
        y = _PAD_Y + row_idx * (row_height + _GAP_Y)
        right_edge = 1.0 - _PAD_X
        total_gaps = _GAP_X * (len(defs) - 1)
        usable_width = right_edge - left_pad - total_gaps
        total_weight = sum(item.weight for item in defs)
        unit_width = usable_width / total_weight

        cursor_x = left_pad
        for col_idx, item in enumerate(defs):
            key_width = item.weight * unit_width
            if col_idx == len(defs) - 1:
                # Snap final key edge cleanly to right_edge without floating-point overshoot.
                key_width = right_edge - cursor_x
            rect = Rect(x=cursor_x, y=y, width=key_width, height=row_height)
            specs.append(
                KeySpec(
                    key_id=item.key_id,
                    label=item.label,
                    shift_label=item.shift_label,
                    char=item.char,
                    shift_char=item.shift_char,
                    rect=rect,
                    row=row_idx,
                    col=col_idx,
                    action=item.action,
                    expected_hand=item.hand,
                    expected_finger=item.finger,
                    is_alpha=item.is_alpha,
                )
            )
            cursor_x += key_width + _GAP_X

    return KeyboardLayout(
        name="qwerty_en",
        keys=tuple(specs),
        default_hud_rect=DEFAULT_HUD_RECT,
    )
