"""Public API surface for the word_decoding domain."""

from virtual_keyboard.word_decoding.api.contracts import (
    DecodedCandidate,
    DecoderConfig,
    LexiconBackendUnavailableError,
    LexiconEntry,
    LexiconProvider,
    TapObservation,
    WordDecoder,
    WordDecodingError,
)
from virtual_keyboard.word_decoding.api.factory import (
    create_word_decoder,
    decode_taps,
    list_lexicon_backends,
    register_lexicon_backend,
)

__all__ = [
    "DecodedCandidate",
    "DecoderConfig",
    "LexiconBackendUnavailableError",
    "LexiconEntry",
    "LexiconProvider",
    "TapObservation",
    "WordDecoder",
    "WordDecodingError",
    "create_word_decoder",
    "decode_taps",
    "list_lexicon_backends",
    "register_lexicon_backend",
]
