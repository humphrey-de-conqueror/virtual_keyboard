"""Contract tests verifying keyboard_layout metadata.json exports and DTO validation."""

from __future__ import annotations

import json
import string
from pathlib import Path

import pytest

from virtual_keyboard.keyboard_layout import api
from virtual_keyboard.keyboard_layout.api import (
    KeyAction,
    KeyboardLayout,
    KeyHit,
    KeySpec,
    Rect,
    get_qwerty_layout,
)


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "keyboard_layout"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["deployment"]["mode"] == "embedded"
    assert meta["dependencies"] == []

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_qwerty_layout_completeness() -> None:
    layout = get_qwerty_layout()
    assert layout.name == "qwerty_en"
    assert len(layout.keys) == 44

    alpha_chars = {k.char for k in layout.alpha_keys()}
    assert alpha_chars == set(string.ascii_lowercase)
    assert len(layout.alpha_keys()) == 26

    for digit in string.digits:
        key = layout.key_by_id(digit)
        assert key is not None and key.char == digit

    assert layout.key_by_char("a") == layout.key_by_id("A")
    assert layout.key_by_char("A") == layout.key_by_id("A")
    assert layout.key_by_char("") is None

    actions = {k.action for k in layout.keys}
    assert actions == {
        KeyAction.CHAR,
        KeyAction.SPACE,
        KeyAction.BACKSPACE,
        KeyAction.ENTER,
        KeyAction.SHIFT,
        KeyAction.CLEAR,
        KeyAction.MODE_TOGGLE,
    }


def test_dto_validation_rules() -> None:
    with pytest.raises(ValueError, match="width"):
        Rect(x=0.1, y=0.1, width=0.0, height=0.2)
    with pytest.raises(ValueError, match="height"):
        Rect(x=0.1, y=0.1, width=0.2, height=-0.1)
    with pytest.raises(ValueError, match="Rect.x"):
        Rect(x=-0.1, y=0.1, width=0.2, height=0.2)
    with pytest.raises(ValueError, match="x=1.0"):
        Rect(x=0.8, y=0.1, width=0.3, height=0.2)
    with pytest.raises(ValueError, match="y=1.0"):
        Rect(x=0.1, y=0.9, width=0.2, height=0.2)

    valid_rect = Rect(x=0.1, y=0.1, width=0.2, height=0.2)
    with pytest.raises(ValueError, match="margin"):
        valid_rect.contains(0.2, 0.2, margin=-0.01)

    with pytest.raises(ValueError, match="key_id"):
        KeySpec("", "A", "A", "a", "A", valid_rect, 0, 0)
    with pytest.raises(ValueError, match="row"):
        KeySpec("A", "A", "A", "a", "A", valid_rect, -1, 0)
    with pytest.raises(ValueError, match="col"):
        KeySpec("A", "A", "A", "a", "A", valid_rect, 0, -1)

    spec = KeySpec("A", "A", "A", "a", "A", valid_rect, 0, 0)
    with pytest.raises(ValueError, match="distance"):
        KeyHit(key=spec, distance=-0.1)

    with pytest.raises(ValueError, match="name"):
        KeyboardLayout("", (spec,), valid_rect)
    with pytest.raises(ValueError, match="empty"):
        KeyboardLayout("empty", (), valid_rect)
    with pytest.raises(ValueError, match="Duplicate"):
        KeyboardLayout("dup", (spec, spec), valid_rect)
