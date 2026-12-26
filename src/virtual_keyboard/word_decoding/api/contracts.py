"""Public contracts, DTOs, exceptions, and protocols for word_decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from virtual_keyboard.keyboard_layout.api import ExpectedFinger, ExpectedHand


class WordDecodingError(RuntimeError):
    """Base error raised by word decoding components."""


class LexiconBackendUnavailableError(WordDecodingError):
    """Raised when an optional lexicon backend dependency is not installed."""


def _coerce_hand(value: ExpectedHand | str | None) -> ExpectedHand | None:
    if value is None:
        return None
    raw = value.value if isinstance(value, ExpectedHand) else str(value)
    normalized = raw.strip().lower()
    if normalized in ("", "either", "unknown"):
        return None
    if normalized == ExpectedHand.LEFT.value:
        return ExpectedHand.LEFT
    if normalized == ExpectedHand.RIGHT.value:
        return ExpectedHand.RIGHT
    raise ValueError(
        f"TapObservation.hand must be 'left', 'right', 'either', 'unknown', or None, got {value!r}"
    )


def _coerce_finger(value: ExpectedFinger | str | None) -> ExpectedFinger | None:
    if value is None:
        return None
    raw = value.value if isinstance(value, ExpectedFinger) else str(value)
    normalized = raw.strip().lower()
    if normalized in ("", "any", "unknown"):
        return None
    for candidate in (
        ExpectedFinger.THUMB,
        ExpectedFinger.INDEX,
        ExpectedFinger.MIDDLE,
        ExpectedFinger.RING,
        ExpectedFinger.PINKY,
    ):
        if normalized == candidate.value:
            return candidate
    raise ValueError(
        "TapObservation.finger must be one of thumb/index/middle/ring/pinky/any/unknown or None, "
        f"got {value!r}"
    )


@dataclass(frozen=True)
class LexiconEntry:
    """Single lowercase ASCII alpha word paired with its Zipf frequency score."""

    word: str
    zipf: float

    def __post_init__(self) -> None:
        normalized = self.word.strip().lower()
        if not normalized or not (normalized.isascii() and normalized.isalpha()):
            raise ValueError(
                f"LexiconEntry.word must be non-empty ASCII letters, got {self.word!r}"
            )
        if not math.isfinite(self.zipf) or self.zipf < 0.0:
            raise ValueError(f"LexiconEntry.zipf must be finite and >= 0.0, got {self.zipf!r}")
        object.__setattr__(self, "word", normalized)


@dataclass(frozen=True)
class TapObservation:
    """Keyboard-local tap coordinate and optional hand/finger prior metadata."""

    x: float
    y: float
    hand: ExpectedHand | None = None
    finger: ExpectedFinger | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError(
                f"TapObservation coordinates must be finite, got ({self.x!r}, {self.y!r})"
            )
        object.__setattr__(self, "hand", _coerce_hand(self.hand))
        object.__setattr__(self, "finger", _coerce_finger(self.finger))
        if not math.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"TapObservation.confidence must be finite in [0.0, 1.0], got {self.confidence!r}"
            )


@dataclass(frozen=True)
class DecodedCandidate:
    """Ranked candidate word returned by a ``WordDecoder``."""

    word: str
    score: float
    probability: float
    spatial_score: float = 0.0
    prior_score: float = 0.0

    def __post_init__(self) -> None:
        if not self.word:
            raise ValueError("DecodedCandidate.word must be a non-empty string")
        if not math.isfinite(self.score):
            raise ValueError(f"DecodedCandidate.score must be finite, got {self.score!r}")
        if not math.isfinite(self.probability) or not (0.0 <= self.probability <= 1.0):
            raise ValueError(
                f"DecodedCandidate.probability must be in [0.0, 1.0], got {self.probability!r}"
            )
        if not math.isfinite(self.spatial_score):
            raise ValueError(
                f"DecodedCandidate.spatial_score must be finite, got {self.spatial_score!r}"
            )
        if not math.isfinite(self.prior_score):
            raise ValueError(
                f"DecodedCandidate.prior_score must be finite, got {self.prior_score!r}"
            )


@dataclass(frozen=True)
class DecoderConfig:
    """Configuration aligned with ``[decoder]`` in ``config.example.toml``."""

    backend: str = "auto"
    language: str = "en"
    lexicon_size: int = 30000
    sigma_x: float = 0.055
    sigma_y: float = 0.11
    finger_bonus: float = 1.2
    hand_mismatch_penalty: float = 1.5
    prior_weight: float = 0.5
    beam_width: int = 32
    top_k: int = 3
    include_raw_fallback: bool = True

    def __post_init__(self) -> None:
        backend = self.backend.strip().lower()
        language = self.language.strip().lower()
        if not backend:
            raise ValueError("DecoderConfig.backend must be a non-empty string")
        if not language:
            raise ValueError("DecoderConfig.language must be a non-empty string")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "language", language)
        if self.lexicon_size < 1:
            raise ValueError(f"DecoderConfig.lexicon_size must be >= 1, got {self.lexicon_size}")
        if not math.isfinite(self.sigma_x) or self.sigma_x <= 0.0:
            raise ValueError(f"DecoderConfig.sigma_x must be > 0, got {self.sigma_x}")
        if not math.isfinite(self.sigma_y) or self.sigma_y <= 0.0:
            raise ValueError(f"DecoderConfig.sigma_y must be > 0, got {self.sigma_y}")
        if not math.isfinite(self.finger_bonus) or self.finger_bonus < 0.0:
            raise ValueError(f"DecoderConfig.finger_bonus must be >= 0, got {self.finger_bonus}")
        if not math.isfinite(self.hand_mismatch_penalty) or self.hand_mismatch_penalty < 0.0:
            raise ValueError(
                "DecoderConfig.hand_mismatch_penalty must be >= 0, "
                f"got {self.hand_mismatch_penalty}"
            )
        if not math.isfinite(self.prior_weight) or self.prior_weight < 0.0:
            raise ValueError(f"DecoderConfig.prior_weight must be >= 0, got {self.prior_weight}")
        if self.beam_width < 1:
            raise ValueError(f"DecoderConfig.beam_width must be >= 1, got {self.beam_width}")
        if self.top_k < 1:
            raise ValueError(f"DecoderConfig.top_k must be >= 1, got {self.top_k}")


@runtime_checkable
class LexiconProvider(Protocol):
    """Port implemented by lexicon backends such as ``wordfreq`` or fallback wordlists."""

    @property
    def name(self) -> str: ...

    def load_words(
        self, *, language: str = "en", max_words: int = 30000
    ) -> tuple[LexiconEntry, ...]: ...


@runtime_checkable
class WordDecoder(Protocol):
    """Unified contract for probabilistic tap-sequence word decoders."""

    @property
    def config(self) -> DecoderConfig: ...

    @property
    def lexicon_name(self) -> str: ...

    @property
    def lexicon_size(self) -> int: ...

    def decode(
        self,
        taps: Sequence[TapObservation],
        *,
        top_k: int | None = None,
        partial: bool = False,
    ) -> list[DecodedCandidate]: ...
