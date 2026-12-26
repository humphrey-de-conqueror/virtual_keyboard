"""Unit tests for TextBuffer editing, current_word tracking, and max_chars capping."""

from __future__ import annotations

import pytest

from virtual_keyboard.key_output.entities import TextBuffer
from virtual_keyboard.typing_engine.api import KeyEvent, KeyEventAction


def _ev(action: KeyEventAction, text: str = "", replace_count: int = 0) -> KeyEvent:
    return KeyEvent(
        action=action,
        key_id=action.value.upper(),
        text=text,
        replace_count=replace_count,
    )


def test_text_buffer_basic_edits_and_current_word() -> None:
    buf = TextBuffer()
    buf.apply(_ev(KeyEventAction.BACKSPACE))
    assert buf.text == ""
    assert buf.current_word == ""

    for ch in "hel":
        buf.apply(_ev(KeyEventAction.CHAR, ch))
    assert buf.text == "hel"
    assert buf.current_word == "hel"

    buf.apply(_ev(KeyEventAction.SHIFT))
    buf.apply(_ev(KeyEventAction.MODE_TOGGLE))
    assert buf.text == "hel"

    buf.apply(_ev(KeyEventAction.BACKSPACE))
    buf.apply(_ev(KeyEventAction.CHAR, "l"))
    buf.apply(_ev(KeyEventAction.CHAR, "l"))
    buf.apply(_ev(KeyEventAction.CHAR, "o"))
    assert buf.text == "hello"
    assert buf.current_word == "hello"

    buf.apply(_ev(KeyEventAction.SPACE))
    assert buf.text == "hello "
    assert buf.current_word == ""

    buf.apply(_ev(KeyEventAction.CHAR, "w"))
    buf.apply(_ev(KeyEventAction.ENTER))
    assert buf.text == "hello w\n"
    assert buf.current_word == ""

    buf.apply(_ev(KeyEventAction.CLEAR))
    assert buf.text == ""
    assert buf.event_count == 14


def test_text_buffer_replace_word_and_max_chars() -> None:
    buf = TextBuffer(max_chars=12, initial_text="hi teh")
    assert buf.current_word == "teh"

    buf.apply(_ev(KeyEventAction.REPLACE_WORD, text="the ", replace_count=3))
    assert buf.text == "hi the "
    assert buf.current_word == ""

    # replace_count exceeding buffer length clamps safely.
    buf.apply(_ev(KeyEventAction.REPLACE_WORD, text="world", replace_count=99))
    assert buf.text == "world"
    assert buf.current_word == "world"

    # max_chars keeps suffix.
    buf.apply(_ev(KeyEventAction.CHAR, "0123456789"))
    assert len(buf.text) == 12
    assert buf.text == "rld0123456789"[-12:]

    with pytest.raises(ValueError, match="max_chars"):
        TextBuffer(max_chars=0)
