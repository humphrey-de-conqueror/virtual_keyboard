"""Registry and factory helpers for constructing sensor backends."""

from __future__ import annotations

from collections.abc import Callable

from virtual_keyboard.sensing.api.contracts import (
    SensorBackend,
    SensorBackendUnavailableError,
    SensorConfig,
)
from virtual_keyboard.sensing.infrastructure import (
    SyntheticSensor,
    VideoFileSensor,
    WebcamSensor,
)

SensorFactory = Callable[[SensorConfig], SensorBackend]

_BACKEND_REGISTRY: dict[str, SensorFactory] = {
    "synthetic": SyntheticSensor,
    "video": VideoFileSensor,
    "webcam": WebcamSensor,
}


def list_sensor_backends() -> tuple[str, ...]:
    """Return sorted names of all registered sensor backends."""
    return tuple(sorted(_BACKEND_REGISTRY))


def register_sensor_backend(
    name: str,
    factory: SensorFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom sensor backend factory (e.g. RealSense, stereo IR)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Sensor backend name must be a non-empty string")
    if key in _BACKEND_REGISTRY and not overwrite:
        raise ValueError(
            f"Sensor backend '{key}' is already registered; pass overwrite=True to replace it"
        )
    _BACKEND_REGISTRY[key] = factory


def create_sensor(config: SensorConfig | None = None) -> SensorBackend:
    """Instantiate a closed sensor backend matching ``config.backend``."""
    cfg = config or SensorConfig()
    key = cfg.backend.strip().lower()
    factory = _BACKEND_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_sensor_backends())
        raise SensorBackendUnavailableError(
            f"Unknown sensor backend '{cfg.backend}'. Available backends: {available}"
        )
    return factory(cfg)


def open_sensor(config: SensorConfig | None = None) -> SensorBackend:
    """Create and open a sensor backend ready for reading or context-manager use."""
    sensor = create_sensor(config)
    sensor.open()
    return sensor
