"""Public contracts, DTOs, exceptions, and protocols for the key_output domain."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from virtual_keyboard.typing_engine.api import KeyEvent


class KeyOutputError(RuntimeError):
    """Base error raised by key output backends."""


class OSInputUnavailableError(KeyOutputError):
    """Raised when OS keystroke injection is unavailable or lacks permissions."""


class OutputMode(str, Enum):
    """Keystroke destination mode (PREVIEW is always the safe default)."""

    PREVIEW = "preview"
    OS = "os"


@dataclass(frozen=True)
class OutputConfig:
    """Typed configuration aligned with ``[output]`` in ``config.example.toml``."""

    mode: OutputMode | str = OutputMode.PREVIEW
    max_buffer_chars: int = 4096
    paused: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.mode, OutputMode):
            mode_val = self.mode
        elif isinstance(self.mode, str):
            norm = self.mode.strip().lower()
            try:
                mode_val = OutputMode(norm)
            except ValueError as exc:
                allowed = ", ".join(m.value for m in OutputMode)
                raise ValueError(
                    f"OutputConfig.mode must be one of ({allowed}), got '{self.mode}'"
                ) from exc
        else:
            raise ValueError(f"OutputConfig.mode must be OutputMode or str, got {type(self.mode)}")
        object.__setattr__(self, "mode", mode_val)

        if self.max_buffer_chars < 1:
            raise ValueError(
                f"OutputConfig.max_buffer_chars must be >= 1, got {self.max_buffer_chars}"
            )


@dataclass(frozen=True)
class BufferSnapshot:
    """Read-only snapshot of output buffer state for HUD consumers."""

    text: str
    current_word: str
    mode: OutputMode
    paused: bool = False
    event_count: int = 0
    last_error: str = ""

    @property
    def is_live_os_input(self) -> bool:
        return self.mode == OutputMode.OS and not self.paused


@runtime_checkable
class OutputBackend(Protocol):
    """Unified contract for preview-only and OS keystroke injection adapters."""

    @property
    def mode(self) -> OutputMode: ...

    @property
    def paused(self) -> bool: ...

    def emit(self, event: KeyEvent) -> BufferSnapshot: ...

    def snapshot(self) -> BufferSnapshot: ...

    def set_paused(self, paused: bool) -> None: ...

    def clear(self) -> BufferSnapshot: ...

    def close(self) -> None: ...

    def __enter__(self) -> OutputBackend: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
