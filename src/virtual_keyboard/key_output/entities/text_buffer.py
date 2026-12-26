"""Pure in-memory text buffer tracking typed text and word-replacement edits."""

from __future__ import annotations

from virtual_keyboard.typing_engine.api import KeyEvent, KeyEventAction


class TextBuffer:
    """Mutable bounded buffer applying ``KeyEvent`` edits deterministically."""

    def __init__(self, max_chars: int = 4096, initial_text: str = "") -> None:
        if max_chars < 1:
            raise ValueError(f"max_chars must be >= 1, got {max_chars}")
        self._max_chars = max_chars
        self._text = initial_text[-max_chars:] if len(initial_text) > max_chars else initial_text
        self._event_count = 0

    @property
    def text(self) -> str:
        return self._text

    @property
    def event_count(self) -> int:
        return self._event_count

    @property
    def current_word(self) -> str:
        """Trailing contiguous non-whitespace characters in the buffer."""
        if not self._text or self._text[-1].isspace():
            return ""
        idx = len(self._text)
        while idx > 0 and not self._text[idx - 1].isspace():
            idx -= 1
        return self._text[idx:]

    def apply(self, event: KeyEvent) -> None:
        """Apply a single ``KeyEvent`` to the buffer."""
        action = event.action
        if action == KeyEventAction.CHAR:
            self._text += event.text
        elif action == KeyEventAction.SPACE:
            self._text += event.text or " "
        elif action == KeyEventAction.BACKSPACE:
            if self._text:
                self._text = self._text[:-1]
        elif action == KeyEventAction.ENTER:
            self._text += event.text or "\n"
        elif action == KeyEventAction.CLEAR:
            self._text = ""
        elif action == KeyEventAction.REPLACE_WORD:
            erase = min(event.replace_count, len(self._text))
            prefix = self._text[:-erase] if erase > 0 else self._text
            self._text = prefix + event.text
        elif action in (KeyEventAction.SHIFT, KeyEventAction.MODE_TOGGLE):
            pass

        if len(self._text) > self._max_chars:
            self._text = self._text[-self._max_chars :]
        self._event_count += 1

    def clear(self) -> None:
        """Reset buffered text to empty."""
        self._text = ""
