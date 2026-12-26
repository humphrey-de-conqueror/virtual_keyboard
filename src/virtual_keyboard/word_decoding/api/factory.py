"""Registry, caching, and factory helpers for constructing word decoders."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from virtual_keyboard.keyboard_layout.api import KeyboardLayout, get_qwerty_layout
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
from virtual_keyboard.word_decoding.entities import SpatialBeamWordDecoder
from virtual_keyboard.word_decoding.infrastructure import (
    FallbackLexiconProvider,
    WordfreqLexiconProvider,
)

LexiconProviderFactory = Callable[[], LexiconProvider]

_LEXICON_REGISTRY: dict[str, LexiconProviderFactory] = {
    "fallback": FallbackLexiconProvider,
    "wordfreq": WordfreqLexiconProvider,
}

_LEXICON_CACHE: dict[tuple[str, str, int], tuple[LexiconEntry, ...]] = {}
_DEFAULT_DECODER_CACHE: dict[tuple[str, str, int, DecoderConfig], WordDecoder] = {}


def list_lexicon_backends() -> tuple[str, ...]:
    """Return sorted names of all registered lexicon backends."""
    return tuple(sorted(_LEXICON_REGISTRY))


def register_lexicon_backend(
    name: str,
    factory: LexiconProviderFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom lexicon provider factory."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Lexicon backend name must be a non-empty string")
    if key in _LEXICON_REGISTRY and not overwrite:
        raise ValueError(
            f"Lexicon backend '{key}' is already registered; pass overwrite=True to replace it"
        )
    _LEXICON_REGISTRY[key] = factory
    for cache_key in [k for k in _LEXICON_CACHE if k[0] == key]:
        del _LEXICON_CACHE[cache_key]
    _DEFAULT_DECODER_CACHE.clear()


def _load_cached(provider_name: str, language: str, max_words: int) -> tuple[LexiconEntry, ...]:
    cache_key = (provider_name, language, max_words)
    cached = _LEXICON_CACHE.get(cache_key)
    if cached is not None:
        return cached
    factory = _LEXICON_REGISTRY.get(provider_name)
    if factory is None:
        available = ", ".join(list_lexicon_backends())
        raise WordDecodingError(
            f"Unknown lexicon backend '{provider_name}'. Available backends: {available}"
        )
    provider = factory()
    entries = tuple(provider.load_words(language=language, max_words=max_words))
    _LEXICON_CACHE[cache_key] = entries
    return entries


def _resolve_entries(
    cfg: DecoderConfig,
    lexicon: LexiconProvider | Sequence[LexiconEntry] | None,
) -> tuple[str, tuple[LexiconEntry, ...]]:
    if lexicon is not None:
        if isinstance(lexicon, LexiconProvider):
            entries = tuple(lexicon.load_words(language=cfg.language, max_words=cfg.lexicon_size))
            return lexicon.name, entries
        return "custom", tuple(lexicon)

    backend = cfg.backend.strip().lower()
    if backend == "auto":
        try:
            return "wordfreq", _load_cached("wordfreq", cfg.language, cfg.lexicon_size)
        except LexiconBackendUnavailableError:
            return "fallback", _load_cached("fallback", cfg.language, cfg.lexicon_size)

    return backend, _load_cached(backend, cfg.language, cfg.lexicon_size)


def create_word_decoder(
    config: DecoderConfig | None = None,
    *,
    layout: KeyboardLayout | None = None,
    lexicon: LexiconProvider | Sequence[LexiconEntry] | None = None,
) -> WordDecoder:
    """Create a ``SpatialBeamWordDecoder`` using the requested config, layout, and lexicon."""
    cfg = config or DecoderConfig()
    active_layout = layout or get_qwerty_layout()
    lexicon_name, entries = _resolve_entries(cfg, lexicon)
    return SpatialBeamWordDecoder(
        config=cfg,
        layout=active_layout,
        entries=entries,
        lexicon_name=lexicon_name,
    )


def decode_taps(
    taps: Sequence[TapObservation],
    *,
    config: DecoderConfig | None = None,
    layout: KeyboardLayout | None = None,
    top_k: int | None = None,
    partial: bool = False,
) -> list[DecodedCandidate]:
    """Convenience query decoding a tap sequence with a cached decoder instance."""
    cfg = config or DecoderConfig()
    active_layout = layout or get_qwerty_layout()
    cache_key = (active_layout.name, cfg.backend, cfg.lexicon_size, cfg)
    decoder = _DEFAULT_DECODER_CACHE.get(cache_key)
    if decoder is None:
        decoder = create_word_decoder(cfg, layout=active_layout)
        _DEFAULT_DECODER_CACHE[cache_key] = decoder
    return decoder.decode(taps, top_k=top_k, partial=partial)
