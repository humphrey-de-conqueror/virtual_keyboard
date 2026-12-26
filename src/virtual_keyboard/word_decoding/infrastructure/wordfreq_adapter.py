"""Lazy anti-corruption adapter around the optional ``wordfreq`` library."""

from __future__ import annotations

from typing import Any

from virtual_keyboard.word_decoding.api.contracts import (
    LexiconBackendUnavailableError,
    LexiconEntry,
    WordDecodingError,
)


class WordfreqLexiconProvider:
    """Loads top-N lowercase ASCII alpha words and Zipf scores via ``wordfreq``."""

    def __init__(self, *, wordfreq_module: Any = None) -> None:
        self._wf = wordfreq_module

    @property
    def name(self) -> str:
        return "wordfreq"

    def _get_module(self) -> Any:
        if self._wf is not None:
            return self._wf
        try:
            import wordfreq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LexiconBackendUnavailableError(
                "Optional dependency 'wordfreq' is not installed. "
                'Install it with: pip install -e ".[decoding]"'
            ) from exc
        self._wf = wordfreq
        return self._wf

    def load_words(
        self, *, language: str = "en", max_words: int = 30000
    ) -> tuple[LexiconEntry, ...]:
        if max_words < 1:
            raise ValueError(f"max_words must be >= 1, got {max_words}")
        lang = language.strip().lower()
        if not lang:
            raise ValueError("language must be a non-empty string")

        wf = self._get_module()
        # Oversample because top_n_list includes punctuation, digits, and non-ASCII tokens.
        fetch_count = min(max(int(max_words * 1.4) + 500, max_words), 100000)
        try:
            raw_words = wf.top_n_list(lang, fetch_count)
        except (LookupError, ValueError) as exc:
            raise WordDecodingError(
                f"wordfreq could not load lexicon for language '{lang}': {exc}"
            ) from exc

        dedup: dict[str, float] = {}
        for raw_word in raw_words:
            if not isinstance(raw_word, str):
                continue
            word = raw_word.strip().lower()
            if not word or not (word.isascii() and word.isalpha()):
                continue
            try:
                zipf = float(wf.zipf_frequency(word, lang))
            except (LookupError, ValueError) as exc:
                raise WordDecodingError(
                    f"wordfreq failed while scoring '{word}' for language '{lang}': {exc}"
                ) from exc
            if zipf < 0.0:
                continue
            prev = dedup.get(word)
            if prev is None or zipf > prev:
                dedup[word] = zipf

        ordered = sorted(dedup.items(), key=lambda item: (item[1], item[0]), reverse=True)
        return tuple(LexiconEntry(word=w, zipf=z) for w, z in ordered[:max_words])
