"""Internal key output infrastructure adapters."""

from virtual_keyboard.key_output.infrastructure.preview_adapter import PreviewOnlyAdapter
from virtual_keyboard.key_output.infrastructure.pynput_adapter import (
    PynputOSAdapter,
    format_os_permission_hint,
)

__all__ = [
    "PreviewOnlyAdapter",
    "PynputOSAdapter",
    "format_os_permission_hint",
]
