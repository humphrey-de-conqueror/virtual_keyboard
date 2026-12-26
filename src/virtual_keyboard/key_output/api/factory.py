"""Registry and factory helpers for constructing key output backends."""

from __future__ import annotations

from typing import Protocol

from virtual_keyboard.key_output.api.contracts import (
    KeyOutputError,
    OutputBackend,
    OutputConfig,
    OutputMode,
)
from virtual_keyboard.key_output.infrastructure import (
    PreviewOnlyAdapter,
    PynputOSAdapter,
)


class OutputBackendFactory(Protocol):
    def __call__(
        self,
        config: OutputConfig | None = None,
        *,
        initial_text: str = "",
    ) -> OutputBackend: ...


_OUTPUT_REGISTRY: dict[str, OutputBackendFactory] = {
    OutputMode.OS.value: PynputOSAdapter,
    OutputMode.PREVIEW.value: PreviewOnlyAdapter,
}


def list_output_backends() -> tuple[str, ...]:
    """Return sorted names of all registered key output backends."""
    return tuple(sorted(_OUTPUT_REGISTRY))


def register_output_backend(
    name: str,
    factory: OutputBackendFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom key output backend factory."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Output backend name must be a non-empty string")
    if key in _OUTPUT_REGISTRY and not overwrite:
        raise ValueError(
            f"Output backend '{key}' is already registered; pass overwrite=True to replace it"
        )
    _OUTPUT_REGISTRY[key] = factory


def create_output_backend(
    config: OutputConfig | None = None,
    *,
    initial_text: str = "",
) -> OutputBackend:
    """Create a key output backend matching ``config.mode`` (defaults to safe ``preview``)."""
    cfg = config or OutputConfig(mode=OutputMode.PREVIEW)
    mode_value = cfg.mode.value if isinstance(cfg.mode, OutputMode) else str(cfg.mode)
    key = mode_value.strip().lower()
    factory = _OUTPUT_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_output_backends())
        raise KeyOutputError(
            f"Unknown output backend '{mode_value}'. Available backends: {available}"
        )
    return factory(cfg, initial_text=initial_text)
