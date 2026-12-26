"""Contract tests verifying sensing metadata.json matches api/ exports and DTO rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from virtual_keyboard.sensing import api
from virtual_keyboard.sensing.api import (
    SensorBackend,
    SensorBackendUnavailableError,
    SensorConfig,
    SensorFrame,
    create_sensor,
    list_sensor_backends,
    register_sensor_backend,
)
from virtual_keyboard.sensing.api import factory as sensing_factory


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "sensing"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["deployment"]["mode"] in {"local", "network", "embedded"}
    assert meta["dependencies"] == []

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_default_registered_backends() -> None:
    assert list_sensor_backends() == ("synthetic", "video", "webcam")


def test_create_unknown_backend_raises() -> None:
    with pytest.raises(SensorBackendUnavailableError, match="unknown_ir"):
        create_sensor(SensorConfig(backend="unknown_ir"))


def test_register_custom_backend_and_duplicate_guard() -> None:
    name = "test_custom_ir"
    original_registry = dict(sensing_factory._BACKEND_REGISTRY)
    try:
        register_sensor_backend(name, lambda cfg: create_sensor(SensorConfig(backend="synthetic")))
        assert name in list_sensor_backends()
        sensor = create_sensor(SensorConfig(backend=name))
        assert isinstance(sensor, SensorBackend)

        with pytest.raises(ValueError, match="already registered"):
            register_sensor_backend(
                name, lambda cfg: create_sensor(SensorConfig(backend="synthetic"))
            )

        register_sensor_backend(
            name,
            lambda cfg: create_sensor(SensorConfig(backend="synthetic", width=64, height=48)),
            overwrite=True,
        )
        replaced = create_sensor(SensorConfig(backend=name))
        assert isinstance(replaced, SensorBackend)
    finally:
        sensing_factory._BACKEND_REGISTRY.clear()
        sensing_factory._BACKEND_REGISTRY.update(original_registry)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"height": -1},
        {"fps": 0},
        {"camera_index": -1},
        {"max_frames": -2},
    ],
)
def test_sensor_config_validation(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        SensorConfig(**kwargs)


def test_sensor_frame_validation() -> None:
    good_rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    frame = SensorFrame(timestamp_ms=0, width=6, height=4, rgb=good_rgb)
    assert frame.rgb is not None

    with pytest.raises(ValueError, match="at least one stream"):
        SensorFrame(timestamp_ms=0, width=6, height=4)

    with pytest.raises(ValueError, match="timestamp_ms"):
        SensorFrame(timestamp_ms=-1, width=6, height=4, rgb=good_rgb)

    with pytest.raises(ValueError, match="shape"):
        SensorFrame(timestamp_ms=0, width=8, height=4, rgb=good_rgb)

    with pytest.raises(ValueError, match="uint8"):
        SensorFrame(
            timestamp_ms=0,
            width=6,
            height=4,
            rgb=np.zeros((4, 6, 3), dtype=np.float32),
        )

    with pytest.raises(ValueError, match="ir must have shape"):
        SensorFrame(timestamp_ms=0, width=6, height=4, ir=np.zeros((4, 5), dtype=np.uint8))

    with pytest.raises(ValueError, match="depth must have shape"):
        SensorFrame(timestamp_ms=0, width=6, height=4, depth=np.zeros((5, 6), dtype=np.float32))
