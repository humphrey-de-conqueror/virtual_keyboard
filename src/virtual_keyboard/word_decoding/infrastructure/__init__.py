"""Infrastructure lexicon adapters for word_decoding."""

from virtual_keyboard.word_decoding.infrastructure.fallback_lexicon import FallbackLexiconProvider
from virtual_keyboard.word_decoding.infrastructure.wordfreq_adapter import WordfreqLexiconProvider

__all__ = ["FallbackLexiconProvider", "WordfreqLexiconProvider"]
