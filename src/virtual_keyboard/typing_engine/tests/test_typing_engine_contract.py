"""Contract tests verifying typing_engine metadata.json exports, DTOs, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from virtual_keyboard.hand_tracking.api import Finger, Handedness
from virtual_keyboard.typing_engine import api
from virtual_keyboard.typing_engine.api import (
    AirTouchConfig,
    FingerCursorState,
    KeyEvent,
    KeyEventAction,
    TouchSample,
    TypingConfig,
    TypingEngineError,
    TypingMode,
    TypingModeName,
    create_typing_engine,
    list_typing_modes,
    register_typing_mode,
)
from virtual_keyboard.typing_engine.api import factory as te_factory


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "typing_engine"
    assert meta["version"] == "0.2.0"
    assert meta["deployment"]["mode"] == "embedded"
    assert set(meta["dependencies"]) == {"hand_tracking", "keyboard_layout", "word_decoding"}

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_default_modes_and_registry_lifecycle() -> None:
    assert list_typing_modes() == ("air_touch", "ar_overlay")
    engine = create_typing_engine()
    assert isinstance(engine, TypingMode)

    air_engine = create_typing_engine(TypingConfig(mode=TypingModeName.AIR_TOUCH))
    assert isinstance(air_engine, TypingMode)

    with pytest.raises(TypingEngineError, match="Unknown or unavailable typing mode"):
        te_factory.create_typing_engine(
            type("_Cfg", (), {"mode": "missing"})()  # type: ignore[arg-type]
        )

    original = dict(te_factory._MODE_REGISTRY)
    try:
        register_typing_mode(
            "test_mode",
            lambda cfg=None, *, layout=None: create_typing_engine(
                TypingConfig(mode=TypingModeName.AR_OVERLAY), layout=layout
            ),
        )
        assert "test_mode" in list_typing_modes()

        with pytest.raises(ValueError, match="already registered"):
            register_typing_mode(
                "test_mode",
                lambda cfg=None, *, layout=None: create_typing_engine(
                    TypingConfig(mode=TypingModeName.AR_OVERLAY), layout=layout
                ),
            )

        register_typing_mode(
            "test_mode",
            lambda cfg=None, *, layout=None: create_typing_engine(
                TypingConfig(mode=TypingModeName.AR_OVERLAY), layout=layout
            ),
            overwrite=True,
        )
    finally:
        te_factory._MODE_REGISTRY.clear()
        te_factory._MODE_REGISTRY.update(original)


def test_dto_and_config_validation() -> None:
    with pytest.raises(ValueError, match="calibration_hold_ms"):
        AirTouchConfig(calibration_hold_ms=-1)
    with pytest.raises(ValueError, match="drift_alpha"):
        AirTouchConfig(drift_alpha=1.5)
    with pytest.raises(ValueError, match="strike_vel_threshold"):
        AirTouchConfig(strike_vel_threshold=0.0)
    with pytest.raises(ValueError, match="flexion_delta_deg"):
        AirTouchConfig(flexion_delta_deg=-1.0)
    with pytest.raises(ValueError, match="refractory_ms"):
        AirTouchConfig(refractory_ms=-10)
    with pytest.raises(ValueError, match="idle_stability_threshold"):
        AirTouchConfig(idle_stability_threshold=0.0)
    with pytest.raises(ValueError, match="thumb_space_vel_threshold"):
        AirTouchConfig(thumb_space_vel_threshold=0.0)

    with pytest.raises(ValueError, match="pinch_press_ratio"):
        TypingConfig(pinch_press_ratio=0.4, pinch_release_ratio=0.35)
    with pytest.raises(ValueError, match="pinch_debounce_frames"):
        TypingConfig(pinch_debounce_frames=0)
    with pytest.raises(ValueError, match="key_cooldown_ms"):
        TypingConfig(key_cooldown_ms=-1)
    with pytest.raises(ValueError, match="dwell_ms"):
        TypingConfig(dwell_ms=0)
    with pytest.raises(ValueError, match="hover_hysteresis_margin"):
        TypingConfig(hover_hysteresis_margin=-0.01)
    with pytest.raises(ValueError, match="press_flash_ms"):
        TypingConfig(press_flash_ms=-1)
    with pytest.raises(ValueError, match="min_palm_scale"):
        TypingConfig(min_palm_scale=0.0)

    with pytest.raises(ValueError, match="timestamp_ms"):
        KeyEvent(action=KeyEventAction.CHAR, key_id="A", text="a", timestamp_ms=-1)
    with pytest.raises(ValueError, match="replace_count"):
        KeyEvent(action=KeyEventAction.REPLACE_WORD, key_id="SPACE", replace_count=-1)

    with pytest.raises(ValueError, match="timestamp_ms"):
        TouchSample(0.5, 0.5, Finger.INDEX, Handedness.LEFT, timestamp_ms=-5)
    with pytest.raises(ValueError, match="confidence"):
        TouchSample(0.5, 0.5, Finger.INDEX, Handedness.LEFT, timestamp_ms=0, confidence=1.5)

    with pytest.raises(ValueError, match="pinch_progress"):
        FingerCursorState(Handedness.LEFT, 0.5, 0.5, pinch_progress=1.2)
    with pytest.raises(ValueError, match="dwell_progress"):
        FingerCursorState(Handedness.LEFT, 0.5, 0.5, dwell_progress=-0.1)
