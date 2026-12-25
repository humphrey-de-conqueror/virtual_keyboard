"""Public API surface for the key_output domain."""

from virtual_keyboard.key_output.api.contracts import (
    BufferSnapshot,
    KeyOutputError,
    OSInputUnavailableError,
    OutputBackend,
    OutputConfig,
    OutputMode,
)
from virtual_keyboard.key_output.api.factory import (
    create_output_backend,
    list_output_backends,
    register_output_backend,
)

__all__ = [
    "BufferSnapshot",
    "KeyOutputError",
    "OSInputUnavailableError",
    "OutputBackend",
    "OutputConfig",
    "OutputMode",
    "create_output_backend",
    "list_output_backends",
    "register_output_backend",
]
