"""Unit tests for PreviewOnlyAdapter and mocked PynputOSAdapter (zero host OS calls)."""

from __future__ import annotations

import builtins
import types
from typing import Any

import pytest

from virtual_keyboard.key_output.api import (
    OSInputUnavailableError,
    OutputConfig,
    OutputMode,
    create_output_backend,
)
from virtual_keyboard.key_output.infrastructure import (
    PynputOSAdapter,
    format_os_permission_hint,
)
from virtual_keyboard.typing_engine.api import KeyEvent, KeyEventAction


class _FakeKey:
    space = "KEY_SPACE"
    backspace = "KEY_BACKSPACE"
    enter = "KEY_ENTER"


class _FakeController:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._fail_with = fail_with

    def type(self, text: str) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        self.calls.append(("type", text))

    def tap(self, key: Any) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        self.calls.append(("tap", key))


def _ev(action: KeyEventAction, text: str = "", replace_count: int = 0) -> KeyEvent:
    return KeyEvent(
        action=action,
        key_id=action.value.upper(),
        text=text,
        replace_count=replace_count,
    )


def test_preview_adapter_lifecycle_and_pause() -> None:
    with create_output_backend(
        OutputConfig(mode=OutputMode.PREVIEW), initial_text="hi "
    ) as adapter:
        snap0 = adapter.emit(_ev(KeyEventAction.CHAR, "a"))
        assert snap0.text == "hi a"
        assert snap0.is_live_os_input is False

        adapter.set_paused(True)
        snap_paused = adapter.emit(_ev(KeyEventAction.CHAR, "b"))
        assert snap_paused.text == "hi a"
        assert snap_paused.paused is True

        adapter.set_paused(False)
        snap_cleared = adapter.clear()
        assert snap_cleared.text == ""


def test_pynput_os_adapter_injection_pause_and_safe_clear() -> None:
    ctrl = _FakeController()
    adapter = PynputOSAdapter(
        OutputConfig(mode=OutputMode.OS),
        controller=ctrl,
        key_enum=_FakeKey,
        platform_name="linux",
        env={"DISPLAY": ":0"},
    )
    with adapter:
        snap = adapter.emit(_ev(KeyEventAction.CHAR, "h"))
        assert snap.is_live_os_input is True
        adapter.emit(_ev(KeyEventAction.CHAR, "i"))
        adapter.emit(_ev(KeyEventAction.SPACE))
        adapter.emit(_ev(KeyEventAction.BACKSPACE))
        adapter.emit(_ev(KeyEventAction.REPLACE_WORD, text="hello ", replace_count=2))
        adapter.emit(_ev(KeyEventAction.ENTER))
        adapter.emit(_ev(KeyEventAction.SHIFT))
        adapter.emit(_ev(KeyEventAction.MODE_TOGGLE))
        snap_clear = adapter.emit(_ev(KeyEventAction.CLEAR))
        assert snap_clear.text == ""

        adapter.set_paused(True)
        snap_paused = adapter.emit(_ev(KeyEventAction.CHAR, "x"))
        assert snap_paused.is_live_os_input is False
        assert snap_paused.text == ""

    assert ctrl.calls == [
        ("type", "h"),
        ("type", "i"),
        ("tap", "KEY_SPACE"),
        ("tap", "KEY_BACKSPACE"),
        ("tap", "KEY_BACKSPACE"),
        ("tap", "KEY_BACKSPACE"),
        ("type", "hello "),
        ("tap", "KEY_ENTER"),
    ]


def test_pynput_os_adapter_missing_dep_and_os_error_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _block_pynput(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pynput" or name.startswith("pynput."):
            raise ImportError("mocked missing pynput")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pynput)
    missing = PynputOSAdapter(OutputConfig(mode=OutputMode.OS))
    with pytest.raises(OSInputUnavailableError, match=r"uv sync --extra os-input"):
        missing.emit(_ev(KeyEventAction.CHAR, "a"))

    def _broken_controller() -> Any:
        raise RuntimeError("X11 denied")

    broken_mod = types.SimpleNamespace(Controller=_broken_controller, Key=_FakeKey)
    wayland_adapter = PynputOSAdapter(
        OutputConfig(mode=OutputMode.OS),
        pynput_keyboard_module=broken_mod,
        platform_name="linux",
        env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0"},
    )
    with pytest.raises(OSInputUnavailableError, match="Wayland"):
        wayland_adapter.emit(_ev(KeyEventAction.CHAR, "a"))
    assert "Wayland" in wayland_adapter.snapshot().last_error

    failing_ctrl = _FakeController(fail_with=PermissionError("blocked"))
    mac_adapter = PynputOSAdapter(
        OutputConfig(mode=OutputMode.OS),
        controller=failing_ctrl,
        key_enum=_FakeKey,
        platform_name="darwin",
        env={},
    )
    with pytest.raises(OSInputUnavailableError, match="Accessibility"):
        mac_adapter.emit(_ev(KeyEventAction.CHAR, "a"))
    assert "Accessibility" in mac_adapter.snapshot().last_error

    assert "DISPLAY" in format_os_permission_hint("linux", {})
    assert "elevated" in format_os_permission_hint("win32", {})
