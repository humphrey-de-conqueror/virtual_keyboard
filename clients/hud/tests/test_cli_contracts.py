"""Contract tests for seed config loader, CLI subcommands, and VirtualKeyboardApp hotkeys."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from clients.hud import is_valid_png
from virtual_keyboard import cli
from virtual_keyboard.app import VirtualKeyboardApp
from virtual_keyboard.config import AppConfig, load_config
from virtual_keyboard.key_output.api import (
    OSInputUnavailableError,
    OutputConfig,
    OutputMode,
    create_output_backend,
)
from virtual_keyboard.typing_engine.api import (
    KeyEvent,
    KeyEventAction,
    TriggerMode,
    TypingModeName,
)


def test_load_seed_config_defaults_safe() -> None:
    cfg = load_config()
    assert cfg.sensor.backend == "webcam"
    assert cfg.typing.trigger == TriggerMode.PINCH
    assert cfg.typing.air_touch.calibration_hold_ms == 1500
    assert cfg.typing.air_touch.refractory_ms == 180
    assert cfg.decoder.lexicon_size == 30000
    assert cfg.decoder.sigma_x == 0.055
    assert cfg.decoder.sigma_y == 0.11
    assert cfg.decoder.beam_width == 32
    assert cfg.decoder.top_k == 3
    assert cfg.output.mode == OutputMode.PREVIEW
    assert "config.example.toml" in cfg.config_source

    with pytest.raises(FileNotFoundError):
        load_config("/tmp/definitely_missing_vk_config.toml")


def test_cli_domains_and_doctor_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["domains", "--json"]) == 0
    domains_payload = json.loads(capsys.readouterr().out)
    names = [d["name"] for d in domains_payload["domains"]]
    assert names == [
        "hand_tracking",
        "key_output",
        "keyboard_layout",
        "sensing",
        "typing_engine",
        "word_decoding",
    ]

    assert cli.main(["doctor", "--json"]) == 0
    doctor_payload = json.loads(capsys.readouterr().out)
    assert doctor_payload["default_output_mode"] == "preview"
    assert doctor_payload["dependencies"]["numpy"] is True
    assert isinstance(doctor_payload["cameras"], list)
    assert "synthetic" in doctor_payload["backends"]["sensors"]
    assert "replay" in doctor_payload["backends"]["trackers"]
    assert "ar_overlay" in doctor_payload["backends"]["typing_modes"]
    assert "air_touch" in doctor_payload["backends"]["typing_modes"]
    assert "fallback" in doctor_payload["backends"]["lexicons"]
    assert "wordfreq" in doctor_payload["backends"]["lexicons"]
    assert "preview" in doctor_payload["backends"]["outputs"]


def test_cli_demo_render_writes_valid_png(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_png = tmp_path / "demo_preview.png"
    assert cli.main(["demo-render", str(out_png), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["typed_text"] == "Hi"
    assert summary["width"] == 1280
    assert summary["height"] == 720
    assert summary["bytes_written"] > 1000
    assert is_valid_png(out_png) == (True, 1280, 720)


def test_cli_run_headless_synthetic_and_replay(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "run",
            "--backend",
            "synthetic",
            "--tracker",
            "replay",
            "--headless",
            "--max-frames",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "preview"
    assert payload["is_live_os_input"] is False


def test_app_hotkeys_preserve_buffer_and_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppConfig(output=OutputConfig(mode=OutputMode.PREVIEW))
    app = VirtualKeyboardApp(cfg)

    assert app.handle_hotkey(ord("t")) is True
    assert app.typing_engine.get_visual_state().trigger == TriggerMode.DWELL
    assert app.handle_hotkey(ord("T")) is True
    assert app.typing_engine.get_visual_state().trigger == TriggerMode.PINCH

    assert app.handle_hotkey(ord("p")) is True
    assert app.output_backend.paused is True
    assert app.handle_hotkey(ord("P")) is True
    assert app.output_backend.paused is False

    # Phase 2 AIR_TOUCH is now registered -> toggles cleanly both ways.
    assert app.handle_hotkey(ord("m")) is True
    assert app.typing_engine.get_visual_state().mode == TypingModeName.AIR_TOUCH
    assert app.handle_hotkey(ord("M")) is True
    assert app.typing_engine.get_visual_state().mode == TypingModeName.AR_OVERLAY

    # Simulate OS backend unavailable when pressing 'I' -> stays safely in preview.
    def _fail_os_backend(*args: Any, **kwargs: Any) -> Any:
        raise OSInputUnavailableError("no X11 display")

    monkeypatch.setattr("virtual_keyboard.app.create_output_backend", _fail_os_backend)
    assert app.handle_hotkey(ord("i")) is True
    assert app.output_backend.mode == OutputMode.PREVIEW
    assert "OS input unavailable" in app.notice

    assert app.handle_hotkey(ord("q")) is False
    assert app.handle_hotkey(27) is False


def test_app_air_touch_candidate_hotkey_updates_text_buffer() -> None:
    output = create_output_backend(OutputConfig(mode=OutputMode.PREVIEW), initial_text="hdllo")
    cfg = AppConfig(output=OutputConfig(mode=OutputMode.PREVIEW))
    app = VirtualKeyboardApp(cfg, output_backend=output)

    class _StubEngine:
        layout = app.typing_engine.layout

        def select_candidate(self, index: int, timestamp_ms: int = 0) -> KeyEvent | None:
            if index == 0:
                return KeyEvent(
                    action=KeyEventAction.REPLACE_WORD,
                    key_id="CANDIDATE",
                    text="hello ",
                    timestamp_ms=timestamp_ms,
                    replace_count=5,
                    candidates=("hello", "jello"),
                )
            return None

    app._typing_engine = _StubEngine()  # type: ignore[assignment]
    assert app.handle_hotkey(ord("1")) is True
    assert app.output_backend.snapshot().text == "hello "
    assert "Candidate: hello" in app.notice


def test_cli_run_video_auto_selects_video_backend(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["run", "--video", "/tmp/nonexistent_vk_clip.mp4", "--headless"])
    assert rc == 1
    stderr = capsys.readouterr().err
    assert "Video file not found" in stderr

