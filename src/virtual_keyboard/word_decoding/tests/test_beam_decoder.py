"""Unit tests for SpatialBeamWordDecoder accuracy, priors, partial completion, and edge cases."""

from __future__ import annotations

import random

import pytest

from virtual_keyboard.keyboard_layout.api import ExpectedFinger, ExpectedHand, get_qwerty_layout
from virtual_keyboard.word_decoding.api import (
    DecoderConfig,
    LexiconEntry,
    TapObservation,
    create_word_decoder,
)


def _taps_for_word(
    word: str,
    *,
    include_priors: bool = True,
    rng: random.Random | None = None,
    dx_sigma: float = 0.0,
    dy_sigma: float = 0.0,
) -> list[TapObservation]:
    layout = get_qwerty_layout()
    taps: list[TapObservation] = []
    for ch in word:
        key = layout.key_by_char(ch)
        assert key is not None, f"Missing key for '{ch}'"
        dx = rng.gauss(0.0, dx_sigma) if rng and dx_sigma > 0.0 else 0.0
        dy = rng.gauss(0.0, dy_sigma) if rng and dy_sigma > 0.0 else 0.0
        taps.append(
            TapObservation(
                x=key.rect.center_x + dx,
                y=key.rect.center_y + dy,
                hand=key.expected_hand if include_priors else None,
                finger=key.expected_finger if include_priors else None,
            )
        )
    return taps


def _midpoint_tap(
    ch1: str,
    ch2: str,
    *,
    hand: ExpectedHand | None = None,
    finger: ExpectedFinger | None = None,
) -> TapObservation:
    layout = get_qwerty_layout()
    k1 = layout.key_by_char(ch1)
    k2 = layout.key_by_char(ch2)
    assert k1 is not None and k2 is not None
    return TapObservation(
        x=(k1.rect.center_x + k2.rect.center_x) * 0.5,
        y=(k1.rect.center_y + k2.rect.center_y) * 0.5,
        hand=hand,
        finger=finger,
    )


def test_clean_taps_decode_top1() -> None:
    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    for word in ("hello", "keyboard", "virtual", "world", "typing", "air"):
        cands = decoder.decode(_taps_for_word(word))
        assert cands, f"Expected candidates for '{word}'"
        assert cands[0].word == word
        total_prob = sum(c.probability for c in cands)
        assert 0.0 < cands[0].probability <= 1.0
        assert total_prob <= 1.0 + 1e-9


def test_noisy_gaussian_taps_decode_accurately() -> None:
    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    targets = ("hello", "keyboard", "virtual")
    seeds = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    top3_hits = 0
    top1_hits = 0
    total = len(targets) * len(seeds)

    for target in targets:
        for seed in seeds:
            rng = random.Random(seed)
            taps = _taps_for_word(
                target,
                include_priors=True,
                rng=rng,
                dx_sigma=0.035,
                dy_sigma=0.065,
            )
            cands = decoder.decode(taps, top_k=3)
            words = [c.word for c in cands]
            if words and words[0] == target:
                top1_hits += 1
            if target in words:
                top3_hits += 1

    assert top1_hits >= int(total * 0.8), f"top1_hits={top1_hits}/{total}"
    assert top3_hits >= int(total * 0.9), f"top3_hits={top3_hits}/{total}"


def test_neighbor_key_slip_recovery() -> None:
    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    hello_slip = _taps_for_word("hdllo", include_priors=False)
    assert decoder.decode(hello_slip)[0].word == "hello"

    keyboard_slip = _taps_for_word("krybpard", include_priors=False)
    assert decoder.decode(keyboard_slip)[0].word == "keyboard"


def test_finger_and_hand_prior_disambiguation() -> None:
    layout = get_qwerty_layout()
    equal_lexicon = (
        LexiconEntry(word="dog", zipf=5.0),
        LexiconEntry(word="fog", zipf=5.0),
        LexiconEntry(word="gold", zipf=5.0),
        LexiconEntry(word="hold", zipf=5.0),
    )
    decoder = create_word_decoder(DecoderConfig(), layout=layout, lexicon=equal_lexicon)

    og_taps = _taps_for_word("og", include_priors=False)
    dog_cands = decoder.decode(
        [
            _midpoint_tap("d", "f", hand=ExpectedHand.LEFT, finger=ExpectedFinger.MIDDLE),
            *og_taps,
        ]
    )
    fog_cands = decoder.decode(
        [
            _midpoint_tap("d", "f", hand=ExpectedHand.LEFT, finger=ExpectedFinger.INDEX),
            *og_taps,
        ]
    )
    assert dog_cands[0].word == "dog"
    assert fog_cands[0].word == "fog"

    old_taps = _taps_for_word("old", include_priors=False)
    gold_cands = decoder.decode(
        [
            _midpoint_tap("g", "h", hand=ExpectedHand.LEFT, finger=ExpectedFinger.INDEX),
            *old_taps,
        ]
    )
    hold_cands = decoder.decode(
        [
            _midpoint_tap("g", "h", hand=ExpectedHand.RIGHT, finger=ExpectedFinger.INDEX),
            *old_taps,
        ]
    )
    assert gold_cands[0].word == "gold"
    assert hold_cands[0].word == "hold"


def test_prior_vs_spatial_tradeoff() -> None:
    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    ello_taps = _taps_for_word("ello", include_priors=False)
    midpoint_cands = decoder.decode([_midpoint_tap("h", "j"), *ello_taps])
    assert midpoint_cands[0].word == "hello"

    jello_cands = decoder.decode(_taps_for_word("jello", include_priors=False))
    assert jello_cands[0].word == "jello"


def test_partial_prefix_completion() -> None:
    decoder = create_word_decoder(DecoderConfig(backend="fallback"))
    keyb_words = [c.word for c in decoder.decode(_taps_for_word("keyb"), top_k=3, partial=True)]
    virt_words = [c.word for c in decoder.decode(_taps_for_word("virt"), top_k=3, partial=True)]
    assert "keyboard" in keyb_words
    assert "virtual" in virt_words


def test_edge_cases_and_raw_fallback() -> None:
    decoder_with_raw = create_word_decoder(
        DecoderConfig(include_raw_fallback=True),
        lexicon=(LexiconEntry(word="air", zipf=5.0),),
    )
    decoder_no_raw = create_word_decoder(
        DecoderConfig(include_raw_fallback=False),
        lexicon=(LexiconEntry(word="air", zipf=5.0),),
    )

    assert decoder_with_raw.decode([]) == []
    oov_taps = _taps_for_word("hello", include_priors=False)
    fallback_cands = decoder_with_raw.decode(oov_taps)
    assert len(fallback_cands) == 1
    assert fallback_cands[0].word == "hello"
    assert fallback_cands[0].probability == 1.0
    assert fallback_cands[0].prior_score == 0.0
    assert decoder_no_raw.decode(oov_taps) == []

    # Exact match with top_k override.
    multi_decoder = create_word_decoder(DecoderConfig(backend="fallback", top_k=3))
    one = multi_decoder.decode(_taps_for_word("hello"), top_k=1)
    assert len(one) == 1
    with pytest.raises(ValueError, match="top_k"):
        multi_decoder.decode(_taps_for_word("hello"), top_k=0)
