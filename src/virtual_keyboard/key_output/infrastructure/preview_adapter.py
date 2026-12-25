"""Safe default preview-only key output adapter (never touches host OS input)."""

from __future__ import annotations

from virtual_keyboard.key_output.api.contracts import (
    BufferSnapshot,
    OutputBackend,
    OutputConfig,
    OutputMode,
)
from virtual_keyboard.key_output.entities import TextBuffer
from virtual_keyboard.typing_engine.api import KeyEvent


class PreviewOnlyAdapter:
    """Buffers typed key events strictly in memory for HUD display."""

    def __init__(
        self,
        config: OutputConfig | None = None,
        *,
        initial_text: str = "",
    ) -> None:
        cfg = config or OutputConfig(mode=OutputMode.PREVIEW)
        self._buffer = TextBuffer(max_chars=cfg.max_buffer_chars, initial_text=initial_text)
        self._paused = cfg.paused

    @property
    def mode(self) -> OutputMode:
        return OutputMode.PREVIEW

    @property
    def paused(self) -> bool:
        return self._paused

    def emit(self, event: KeyEvent) -> BufferSnapshot:
        if not self._paused:
            self._buffer.apply(event)
        return self.snapshot()

    def snapshot(self) -> BufferSnapshot:
        return BufferSnapshot(
            text=self._buffer.text,
            current_word=self._buffer.current_word,
            mode=OutputMode.PREVIEW,
            paused=self._paused,
            event_count=self._buffer.event_count,
            last_error="",
        )

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def clear(self) -> BufferSnapshot:
        self._buffer.clear()
        return self.snapshot()

    def close(self) -> None:
        """No external OS resources are held by preview mode."""

    def __enter__(self) -> OutputBackend:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
