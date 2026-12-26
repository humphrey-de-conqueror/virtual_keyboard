"""Contract tests verifying key_output metadata.json exports, defaults, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from virtual_keyboard.key_output import api
from virtual_keyboard.key_output.api import (
    OutputBackend,
    OutputConfig,
    OutputMode,
    create_output_backend,
    list_output_backends,
    register_output_backend,
)
from virtual_keyboard.key_output.api import factory as ko_factory


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "key_output"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["deployment"]["mode"] == "local"
    assert meta["dependencies"] == {"typing_engine": ["KeyEvent", "KeyEventAction"]}

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_default_backend_is_safe_preview_mode() -> None:
    assert list_output_backends() == ("os", "preview")
    backend = create_output_backend()
    assert isinstance(backend, OutputBackend)
    assert backend.mode == OutputMode.PREVIEW
    assert backend.snapshot().is_live_os_input is False


def test_registry_and_output_config_validation() -> None:
    assert OutputConfig(mode="OS").mode == OutputMode.OS
    assert OutputConfig(mode=" preview ").mode == OutputMode.PREVIEW
    with pytest.raises(ValueError, match="OutputConfig.mode"):
        OutputConfig(mode="invalid")
    with pytest.raises(ValueError, match="OutputConfig.mode"):
        OutputConfig(mode=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_buffer_chars"):
        OutputConfig(max_buffer_chars=0)

    original = dict(ko_factory._OUTPUT_REGISTRY)
    try:
        register_output_backend(
            "test_sink",
            lambda cfg=None, *, initial_text="": create_output_backend(
                OutputConfig(mode=OutputMode.PREVIEW), initial_text=initial_text
            ),
        )
        assert "test_sink" in list_output_backends()

        with pytest.raises(ValueError, match="already registered"):
            register_output_backend(
                "test_sink",
                lambda cfg=None, *, initial_text="": create_output_backend(
                    OutputConfig(mode=OutputMode.PREVIEW), initial_text=initial_text
                ),
            )

        register_output_backend(
            "test_sink",
            lambda cfg=None, *, initial_text="": create_output_backend(
                OutputConfig(mode=OutputMode.PREVIEW), initial_text=initial_text
            ),
            overwrite=True,
        )
    finally:
        ko_factory._OUTPUT_REGISTRY.clear()
        ko_factory._OUTPUT_REGISTRY.update(original)
