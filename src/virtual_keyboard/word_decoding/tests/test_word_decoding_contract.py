"""Contract tests verifying word_decoding metadata.json exports, DTOs, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from virtual_keyboard.keyboard_layout.api import ExpectedFinger, ExpectedHand, get_qwerty_layout
from virtual_keyboard.word_decoding import api
from virtual_keyboard.word_decoding.api import (
    DecodedCandidate,
    DecoderConfig,
    LexiconEntry,
    TapObservation,
    WordDecoder,
    WordDecodingError,
    create_word_decoder,
    decode_taps,
    list_lexicon_backends,
    register_lexicon_backend,
)
from virtual_keyboard.word_decoding.api import factory as wd_factory


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "word_decoding"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["deployment"]["mode"] == "embedded"
    assert list(meta["dependencies"]) == ["keyboard_layout"]
    assert set(meta["dependencies"]["keyboard_layout"]) == {
        "ExpectedFinger",
        "ExpectedHand",
        "KeyboardLayout",
        "KeySpec",
        "get_qwerty_layout",
    }

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_dto_and_config_validation() -> None:
    assert LexiconEntry(word=" Hello ", zipf=5.3).word == "hello"
    for bad_word in ("", "don't", "123", "café"):
        with pytest.raises(ValueError, match="LexiconEntry.word"):
            LexiconEntry(word=bad_word, zipf=4.0)
    with pytest.raises(ValueError, match="LexiconEntry.zipf"):
        LexiconEntry(word="hello", zipf=-0.1)

    tap_left = TapObservation(x=0.4, y=0.5, hand="LEFT", finger="INDEX")  # type: ignore[arg-type]
    assert tap_left.hand == ExpectedHand.LEFT
    assert tap_left.finger == ExpectedFinger.INDEX

    for ignored_hand in ("either", "unknown", "", None):
        assert TapObservation(x=0.5, y=0.5, hand=ignored_hand).hand is None  # type: ignore[arg-type]
    for ignored_finger in ("any", "unknown", "", None):
        assert TapObservation(x=0.5, y=0.5, finger=ignored_finger).finger is None  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="TapObservation.hand"):
        TapObservation(x=0.5, y=0.5, hand="foot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="TapObservation.finger"):
        TapObservation(x=0.5, y=0.5, finger="elbow")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coordinates must be finite"):
        TapObservation(x=float("nan"), y=0.5)
    with pytest.raises(ValueError, match="confidence"):
        TapObservation(x=0.5, y=0.5, confidence=1.2)

    cand = DecodedCandidate(word="hello", score=1.0, probability=0.8)
    assert cand.word == "hello"
    with pytest.raises(ValueError, match="probability"):
        DecodedCandidate(word="hello", score=1.0, probability=1.5)

    assert DecoderConfig(backend=" FALLBACK ", language=" EN ").backend == "fallback"
    with pytest.raises(ValueError, match="sigma_x"):
        DecoderConfig(sigma_x=0.0)
    with pytest.raises(ValueError, match="sigma_y"):
        DecoderConfig(sigma_y=-0.1)
    with pytest.raises(ValueError, match="beam_width"):
        DecoderConfig(beam_width=0)
    with pytest.raises(ValueError, match="top_k"):
        DecoderConfig(top_k=0)


def test_registry_and_auto_fallback_factory() -> None:
    assert list_lexicon_backends() == ("fallback", "wordfreq")

    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    assert isinstance(decoder, WordDecoder)
    assert decoder.lexicon_name == "fallback"
    assert decoder.lexicon_size >= 300

    # In offline environments without wordfreq, "auto" falls back cleanly.
    auto_decoder = create_word_decoder(DecoderConfig(backend="auto"))
    assert auto_decoder.lexicon_name in ("wordfreq", "fallback")

    with pytest.raises(WordDecodingError, match="Unknown lexicon backend"):
        create_word_decoder(DecoderConfig(backend="nonexistent"))

    layout = get_qwerty_layout()
    taps = [
        TapObservation(x=key.rect.center_x, y=key.rect.center_y)
        for ch in "hello"
        if (key := layout.key_by_char(ch)) is not None
    ]
    results = decode_taps(taps, config=DecoderConfig(backend="fallback"))
    assert results and results[0].word == "hello"

    orig_reg = dict(wd_factory._LEXICON_REGISTRY)
    orig_cache = dict(wd_factory._LEXICON_CACHE)
    orig_dec = dict(wd_factory._DEFAULT_DECODER_CACHE)
    try:

        class _MiniProvider:
            @property
            def name(self) -> str:
                return "mini"

            def load_words(
                self, *, language: str = "en", max_words: int = 30000
            ) -> tuple[LexiconEntry, ...]:
                del language, max_words
                return (LexiconEntry(word="air", zipf=5.0),)

        register_lexicon_backend("mini", _MiniProvider)
        assert "mini" in list_lexicon_backends()
        with pytest.raises(ValueError, match="already registered"):
            register_lexicon_backend("mini", _MiniProvider)
        register_lexicon_backend("mini", _MiniProvider, overwrite=True)

        custom_decoder = create_word_decoder(DecoderConfig(backend="mini"))
        assert custom_decoder.lexicon_name == "mini"
        assert custom_decoder.lexicon_size == 1
    finally:
        wd_factory._LEXICON_REGISTRY.clear()
        wd_factory._LEXICON_REGISTRY.update(orig_reg)
        wd_factory._LEXICON_CACHE.clear()
        wd_factory._LEXICON_CACHE.update(orig_cache)
        wd_factory._DEFAULT_DECODER_CACHE.clear()
        wd_factory._DEFAULT_DECODER_CACHE.update(orig_dec)
