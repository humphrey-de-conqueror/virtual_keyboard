"""Public API surface for the typing_engine domain."""

from virtual_keyboard.typing_engine.api.contracts import (
    AirTouchConfig,
    FingerCursorState,
    KeyEvent,
    KeyEventAction,
    ModeVisualState,
    TouchSample,
    TriggerMode,
    TypingConfig,
    TypingEngineError,
    TypingMode,
    TypingModeName,
)
from virtual_keyboard.typing_engine.api.factory import (
    create_typing_engine,
    list_typing_modes,
    register_typing_mode,
)

__all__ = [
    "AirTouchConfig",
    "FingerCursorState",
    "KeyEvent",
    "KeyEventAction",
    "ModeVisualState",
    "TouchSample",
    "TriggerMode",
    "TypingConfig",
    "TypingEngineError",
    "TypingMode",
    "TypingModeName",
    "create_typing_engine",
    "list_typing_modes",
    "register_typing_mode",
]
