"""Public API surface for the sensing domain."""

from virtual_keyboard.sensing.api.contracts import (
    CameraDeviceInfo,
    SensorBackend,
    SensorBackendUnavailableError,
    SensorCapabilities,
    SensorConfig,
    SensorError,
    SensorFrame,
)
from virtual_keyboard.sensing.api.factory import (
    create_sensor,
    list_sensor_backends,
    open_sensor,
    register_sensor_backend,
)
from virtual_keyboard.sensing.infrastructure.camera_discovery import discover_cameras
from virtual_keyboard.sensing.infrastructure.ir_depth import IRDepthSensorBase

__all__ = [
    "CameraDeviceInfo",
    "IRDepthSensorBase",
    "SensorBackend",
    "SensorBackendUnavailableError",
    "SensorCapabilities",
    "SensorConfig",
    "SensorError",
    "SensorFrame",
    "create_sensor",
    "discover_cameras",
    "list_sensor_backends",
    "open_sensor",
    "register_sensor_backend",
]
