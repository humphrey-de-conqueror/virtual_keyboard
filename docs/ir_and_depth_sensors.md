# Extending `virtual_keyboard` to IR and Depth Sensors

`virtual_keyboard` isolates camera hardware and hand-pose inference behind two pluggable protocols so RGB webcams work out of the box today while infrared (IR), stereo-IR, RGB-D depth cameras, and native 3D hand trackers plug in cleanly without changing `keyboard_layout`, `word_decoding`, `typing_engine`, `key_output`, or `clients/hud`.

## 1. Architecture Boundary

```text
SensorBackend (sensing.api)
   └── emits SensorFrame(rgb, ir, depth, timestamp_ms, metadata)
HandTracker (hand_tracking.api)
   └── consumes SensorFrame, emits list[HandObservation(landmarks_image, landmarks_world)]
```

Register custom implementations through:
- `virtual_keyboard.sensing.api.register_sensor_backend(name, factory, overwrite=False)`
- `virtual_keyboard.hand_tracking.api.register_hand_tracker(name, factory, overwrite=False)`

Keep third-party SDK imports (`pyrealsense2`, LeapC/Ultraleap bindings, vendor camera drivers) strictly inside `infrastructure/` modules and optional extras in `pyproject.toml`.

## 2. RGB-D & IR Cameras (e.g., Intel RealSense)

Subclass `IRDepthSensorBase` from `virtual_keyboard.sensing.api` — it handles `open()`/`read()`/`close()` context lifecycle, `max_frames` limits, strictly monotonic timestamps, and `SensorFrame` construction:

```python
from __future__ import annotations

import numpy as np

from virtual_keyboard.sensing.api import (
    IRDepthSensorBase,
    SensorCapabilities,
    SensorConfig,
    register_sensor_backend,
)


class RealSenseSensor(IRDepthSensorBase):
    @property
    def capabilities(self) -> SensorCapabilities:
        return SensorCapabilities(
            has_rgb=True,
            has_ir=True,
            has_depth=True,
            provides_3d_hands=False,
            backend_name="realsense",
        )

    def _open_device(self) -> None:
        import pyrealsense2 as rs  # lazy import inside infrastructure adapter

        self._rs = rs
        self._pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self._config.width, self._config.height, rs.format.rgb8, self._config.fps)
        cfg.enable_stream(rs.stream.infrared, 1, self._config.width, self._config.height, rs.format.y8, self._config.fps)
        cfg.enable_stream(rs.stream.depth, self._config.width, self._config.height, rs.format.z16, self._config.fps)
        self._pipeline.start(cfg)

    def _read_streams(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None:
        frames = self._pipeline.wait_for_frames()
        color = frames.get_color_frame()
        ir = frames.get_infrared_frame()
        depth = frames.get_depth_frame()
        rgb_arr = np.asanyarray(color.get_data()) if color else None
        ir_arr = np.asanyarray(ir.get_data()) if ir else None
        depth_arr = np.asanyarray(depth.get_data()) if depth else None
        return (rgb_arr, ir_arr, depth_arr)

    def _close_device(self) -> None:
        self._pipeline.stop()


register_sensor_backend("realsense", lambda cfg: RealSenseSensor(cfg))
```

### Converting IR & Depth Units
`IRDepthSensorBase` provides two pure-NumPy static helpers:
- `IRDepthSensorBase.normalize_ir_to_uint8(ir)` — scales 16-bit or float IR frames safely into `uint8 [0, 255]`.
- `IRDepthSensorBase.depth_to_meters(depth, depth_scale=0.001)` — converts raw `uint16` sensor depth units into `float32` meters while clamping negative values to `0.0`.

> **Important coordinate invariant:** Keep frames **unflipped** inside all `SensorBackend` implementations. Set `mirror_hud` in `SensorConfig` (`SensorFrame.metadata["mirror_hud"]`); mirroring `x` happens solely in the HUD renderer and typing engine projection so anatomical Left/Right handedness stays accurate.

## 3. Grayscale / Stereo IR Cameras

When a camera provides only an IR frame (`rgb=None`, `ir=<H, W>`):
1. Return `(None, ir_array, None)` from `_read_streams()`.
2. To reuse `MediaPipeHandTracker` on IR-only video, normalize IR with `IRDepthSensorBase.normalize_ir_to_uint8(ir)` and replicate across 3 channels (`np.repeat(u8[..., None], 3, axis=2)`) inside a dedicated tracker adapter before handing the RGB-shaped image to MediaPipe.
3. For stereo IR depth recovery, compute disparity outside `typing_engine` and attach metric 3D coordinates directly onto `HandObservation.landmarks_world`.

## 4. Native 3D Hand Trackers (e.g., Ultraleap)

Devices that already emit 21-joint 3D skeletal hands bypass image-based inference altogether by implementing the `HandTracker` protocol from `virtual_keyboard.hand_tracking.api`:

```python
from __future__ import annotations

from virtual_keyboard.hand_tracking.api import (
    HandObservation,
    TrackerConfig,
    register_hand_tracker,
)
from virtual_keyboard.sensing.api import SensorFrame


class UltraleapHandTracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self._config = config or TrackerConfig(backend="ultraleap")

    def process(self, frame: SensorFrame) -> list[HandObservation]:
        # Map vendor 3D joints (in meters) onto the 21 canonical landmark indices:
        #   landmarks_image: normalized (x, y, z) for HUD & AR overlay projection
        #   landmarks_world: metric (x, y, z) for PIP flexion and palm-relative strikes
        return []

    def close(self) -> None:
        pass


register_hand_tracker("ultraleap", UltraleapHandTracker)
```

Once registered, pass `--backend realsense --tracker ultraleap --mode air_touch` to `virtual-keyboard run`. Phase 2 `HomeRowCalibrator` and `TenFingerStrikeDetector` automatically prefer `landmarks_world` over `landmarks_image` whenever populated for computing 3D PIP flexion angles.
