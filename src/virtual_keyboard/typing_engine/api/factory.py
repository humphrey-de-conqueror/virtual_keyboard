"""Registry and factory helpers for constructing typing engines."""

from __future__ import annotations

from typing import Protocol

from virtual_keyboard.keyboard_layout.api import KeyboardLayout
from virtual_keyboard.typing_engine.api.contracts import (
    TypingConfig,
    TypingEngineError,
    TypingMode,
    TypingModeName,
)
from virtual_keyboard.typing_engine.entities import AirTouchEngine, AROverlayEngine
from virtual_keyboard.word_decoding.api import WordDecoder


class TypingModeFactory(Protocol):
    def __call__(
        self,
        config: TypingConfig | None = None,
        *,
        layout: KeyboardLayout | None = None,
    ) -> TypingMode: ...


_MODE_REGISTRY: dict[str, TypingModeFactory] = {
    TypingModeName.AIR_TOUCH.value: AirTouchEngine,
    TypingModeName.AR_OVERLAY.value: AROverlayEngine,
}


def list_typing_modes() -> tuple[str, ...]:
    """Return sorted names of all registered typing engine modes."""
    return tuple(sorted(_MODE_REGISTRY))


def register_typing_mode(
    name: str,
    factory: TypingModeFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom typing engine mode."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Typing mode name must be a non-empty string")
    if key in _MODE_REGISTRY and not overwrite:
        raise ValueError(
            f"Typing mode '{key}' is already registered; pass overwrite=True to replace it"
        )
    _MODE_REGISTRY[key] = factory


def create_typing_engine(
    config: TypingConfig | None = None,
    *,
    layout: KeyboardLayout | None = None,
    decoder: WordDecoder | None = None,
) -> TypingMode:
    """Instantiate a typing engine matching ``config.mode``."""
    cfg = config or TypingConfig()
    mode_value = cfg.mode.value if isinstance(cfg.mode, TypingModeName) else str(cfg.mode)
    key = mode_value.strip().lower()
    factory = _MODE_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_typing_modes())
        raise TypingEngineError(
            f"Unknown or unavailable typing mode '{mode_value}'. Available modes: {available}"
        )
    if decoder is not None and factory is AirTouchEngine:
        return AirTouchEngine(cfg, layout=layout, decoder=decoder)
    return factory(cfg, layout=layout)
