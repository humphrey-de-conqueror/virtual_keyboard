"""Internal sensor infrastructure adapters."""

from virtual_keyboard.sensing.infrastructure.ir_depth import IRDepthSensorBase
from virtual_keyboard.sensing.infrastructure.opencv_sensors import VideoFileSensor, WebcamSensor
from virtual_keyboard.sensing.infrastructure.synthetic import SyntheticSensor

__all__ = [
    "IRDepthSensorBase",
    "SyntheticSensor",
    "VideoFileSensor",
    "WebcamSensor",
]
