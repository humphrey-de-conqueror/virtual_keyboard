"""Opt-in pynput OS keystroke injection adapter (anti-corruption layer)."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

from virtual_keyboard.key_output.api.contracts import (
    BufferSnapshot,
    OSInputUnavailableError,
    OutputBackend,
    OutputConfig,
    OutputMode,
)
from virtual_keyboard.key_output.entities import TextBuffer
from virtual_keyboard.typing_engine.api import KeyEvent, KeyEventAction


def format_os_permission_hint(platform_name: str, env: Mapping[str, str]) -> str:
    """Return an actionable per-OS troubleshooting hint for OS keystroke injection."""
    plat = platform_name.lower()
    if plat == "darwin":
        return (
            "On macOS, grant Accessibility permission to your terminal/Python app under "
            "System Settings -> Privacy & Security -> Accessibility."
        )
    if plat.startswith("linux"):
        session_type = env.get("XDG_SESSION_TYPE", "").strip().lower()
        if env.get("WAYLAND_DISPLAY") or session_type == "wayland":
            return (
                "Wayland restricts global keystroke injection via pynput. "
                "Switch to an X11 session or focus an XWayland target window."
            )
        if not env.get("DISPLAY"):
            return (
                "No X11 DISPLAY environment variable is set (headless session). "
                "Run inside a desktop X11 session or use --output preview."
            )
        return "Verify your X11 session allows synthetic keyboard events."
    if plat.startswith("win"):
        return (
            "On Windows, standard windows accept synthetic input; elevated/admin target "
            "windows require running with matching privileges."
        )
    return "Verify OS accessibility/input permissions or fall back to preview mode."


def _load_pynput_keyboard(module_override: Any | None) -> Any:
    if module_override is not None:
        return module_override
    try:
        from pynput import keyboard as pynput_keyboard
    except ImportError as exc:
        raise OSInputUnavailableError(
            "pynput is required for OS keystroke injection. "
            'Install it with: pip install -e ".[os-input]" (or ".[all]").'
        ) from exc
    return pynput_keyboard


class PynputOSAdapter:
    """Opt-in adapter injecting keystrokes into the active OS window via pynput."""

    def __init__(
        self,
        config: OutputConfig | None = None,
        *,
        initial_text: str = "",
        controller: Any | None = None,
        key_enum: Any | None = None,
        pynput_keyboard_module: Any | None = None,
        platform_name: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        cfg = config or OutputConfig(mode=OutputMode.OS)
        self._buffer = TextBuffer(max_chars=cfg.max_buffer_chars, initial_text=initial_text)
        self._paused = cfg.paused
        self._controller: Any | None = controller
        self._key_enum: Any | None = key_enum
        self._pynput_override = pynput_keyboard_module
        self._platform_name = platform_name if platform_name is not None else sys.platform
        self._env: Mapping[str, str] = env if env is not None else os.environ
        self._last_error = ""

    @property
    def mode(self) -> OutputMode:
        return OutputMode.OS

    @property
    def paused(self) -> bool:
        return self._paused

    def _ensure_controller(self) -> tuple[Any, Any]:
        if self._controller is not None and self._key_enum is not None:
            return self._controller, self._key_enum
        kb_mod = _load_pynput_keyboard(self._pynput_override)
        try:
            if self._controller is None:
                self._controller = kb_mod.Controller()
            if self._key_enum is None:
                self._key_enum = kb_mod.Key
        except Exception as exc:
            hint = format_os_permission_hint(self._platform_name, self._env)
            message = f"Failed to initialize pynput keyboard controller ({exc}). {hint}"
            self._last_error = message
            raise OSInputUnavailableError(message) from exc
        return self._controller, self._key_enum

    def emit(self, event: KeyEvent) -> BufferSnapshot:
        if self._paused:
            return self.snapshot()

        if event.action in (
            KeyEventAction.CHAR,
            KeyEventAction.SPACE,
            KeyEventAction.BACKSPACE,
            KeyEventAction.ENTER,
            KeyEventAction.REPLACE_WORD,
        ):
            self._inject_event(event)

        # CLEAR only resets the local preview buffer; never sends destructive OS hotkeys.
        self._buffer.apply(event)
        return self.snapshot()

    def _inject_event(self, event: KeyEvent) -> None:
        controller, key_enum = self._ensure_controller()
        try:
            action = event.action
            if action == KeyEventAction.CHAR:
                if event.text:
                    controller.type(event.text)
            elif action == KeyEventAction.SPACE:
                controller.tap(key_enum.space)
            elif action == KeyEventAction.BACKSPACE:
                controller.tap(key_enum.backspace)
            elif action == KeyEventAction.ENTER:
                controller.tap(key_enum.enter)
            elif action == KeyEventAction.REPLACE_WORD:
                for _ in range(event.replace_count):
                    controller.tap(key_enum.backspace)
                if event.text:
                    controller.type(event.text)
        except OSInputUnavailableError:
            raise
        except Exception as exc:
            hint = format_os_permission_hint(self._platform_name, self._env)
            message = f"OS keystroke injection failed ({exc}). {hint}"
            self._last_error = message
            raise OSInputUnavailableError(message) from exc
        self._last_error = ""

    def snapshot(self) -> BufferSnapshot:
        return BufferSnapshot(
            text=self._buffer.text,
            current_word=self._buffer.current_word,
            mode=OutputMode.OS,
            paused=self._paused,
            event_count=self._buffer.event_count,
            last_error=self._last_error,
        )

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def clear(self) -> BufferSnapshot:
        self._buffer.clear()
        return self.snapshot()

    def close(self) -> None:
        self._controller = None
        if self._pynput_override is None:
            self._key_enum = None

    def __enter__(self) -> OutputBackend:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
