"""Public API surface for the typing_engine domain."""

from virtual_keyboard.typing_engine.api.contracts import (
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
