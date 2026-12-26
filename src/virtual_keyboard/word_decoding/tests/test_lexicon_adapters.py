"""Unit tests for fallback and wordfreq lexicon adapters plus optional real-SDK smoke test."""

from __future__ import annotations

import builtins
import random
from typing import Any

import pytest

from virtual_keyboard.keyboard_layout.api import get_qwerty_layout
from virtual_keyboard.word_decoding.api import (
    DecoderConfig,
    LexiconBackendUnavailableError,
    TapObservation,
    WordDecodingError,
    create_word_decoder,
)
from virtual_keyboard.word_decoding.infrastructure import (
    FallbackLexiconProvider,
    WordfreqLexiconProvider,
)


def test_fallback_lexicon_determinism_sorting_and_cap() -> None:
    provider = FallbackLexiconProvider()
    assert provider.name == "fallback"

    entries_a = provider.load_words(language="en", max_words=30000)
    entries_b = provider.load_words(language="en", max_words=30000)
    assert entries_a == entries_b
    words = {e.word for e in entries_a}
    for required in ("hello", "keyboard", "virtual", "world", "typing", "air"):
        assert required in words

    # Sorted descending by zipf.
    for prev, curr in zip(entries_a, entries_a[1:], strict=False):
        assert prev.zipf >= curr.zipf

    capped = provider.load_words(language="en", max_words=10)
    assert len(capped) == 10
    with pytest.raises(ValueError, match="max_words"):
        provider.load_words(max_words=0)


class _FakeWordfreq:
    def __init__(self, words: list[str], scores: dict[str, float], *, fail: bool = False) -> None:
        self._words = words
        self._scores = scores
        self._fail = fail

    def top_n_list(self, lang: str, n: int) -> list[str]:
        del n
        if self._fail:
            raise LookupError(f"unsupported language {lang}")
        return list(self._words)

    def zipf_frequency(self, word: str, lang: str) -> float:
        del lang
        return self._scores.get(word, 0.0)


def test_wordfreq_adapter_with_fake_module() -> None:
    fake = _FakeWordfreq(
        words=["Hello", "hello", "123", "don't", "café", "Keyboard", "virtual", "air"],
        scores={"hello": 5.3, "keyboard": 4.9, "virtual": 4.8, "air": 5.4},
    )
    provider = WordfreqLexiconProvider(wordfreq_module=fake)
    assert provider.name == "wordfreq"

    entries = provider.load_words(language="en", max_words=3)
    assert [e.word for e in entries] == ["air", "hello", "keyboard"]

    failing_provider = WordfreqLexiconProvider(wordfreq_module=_FakeWordfreq([], {}, fail=True))
    with pytest.raises(WordDecodingError, match="could not load lexicon"):
        failing_provider.load_words(language="xx", max_words=5)


def test_wordfreq_adapter_raises_unavailable_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "wordfreq":
            raise ImportError("No module named 'wordfreq'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    provider = WordfreqLexiconProvider()
    with pytest.raises(LexiconBackendUnavailableError, match=r"uv sync --extra decoding"):
        provider.load_words(language="en", max_words=10)


def test_wordfreq_real_sdk_smoke() -> None:
    pytest.importorskip("wordfreq")
    decoder = create_word_decoder(DecoderConfig(backend="wordfreq", lexicon_size=30000))
    assert decoder.lexicon_name == "wordfreq"
    assert decoder.lexicon_size >= 25000

    layout = get_qwerty_layout()
    rng = random.Random(42)
    for target in ("hello", "keyboard", "virtual"):
        taps: list[TapObservation] = []
        for ch in target:
            key = layout.key_by_char(ch)
            assert key is not None
            taps.append(
                TapObservation(
                    x=key.rect.center_x + rng.gauss(0.0, 0.025),
                    y=key.rect.center_y + rng.gauss(0.0, 0.045),
                    hand=key.expected_hand,
                    finger=key.expected_finger,
                )
            )
        words = [c.word for c in decoder.decode(taps, top_k=3)]
        assert target in words, f"Expected '{target}' in top-3 {words}"
