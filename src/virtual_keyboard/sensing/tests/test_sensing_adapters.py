"""Unit tests for synthetic, webcam, video-file, and IR/depth sensing adapters."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from virtual_keyboard.sensing.api import (
    CameraDeviceInfo,
    IRDepthSensorBase,
    SensorBackend,
    SensorBackendUnavailableError,
    SensorConfig,
    SensorError,
    create_sensor,
    discover_cameras,
    open_sensor,
)
from virtual_keyboard.sensing.infrastructure import VideoFileSensor, WebcamSensor


class _FakeCapture:
    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        opened: bool = True,
        msec_values: list[float] | None = None,
    ) -> None:
        self._frames = frames
        self._opened = opened
        self._msec_values = msec_values or []
        self._idx = 0
        self.released = False
        self.props: dict[int, Any] = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: Any) -> bool:
        self.props[prop_id] = value
        if prop_id == _FakeCV2.CAP_PROP_POS_FRAMES and value == 0:
            self._idx = 0
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == _FakeCV2.CAP_PROP_POS_MSEC and 0 < self._idx <= len(self._msec_values):
            return self._msec_values[self._idx - 1]
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


class _FakeCV2:
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5
    CAP_PROP_POS_FRAMES = 1
    CAP_PROP_POS_MSEC = 0
    COLOR_BGR2RGB = 4

    def __init__(self, cap: _FakeCapture) -> None:
        self._cap = cap
        self.last_source: Any = None

    def VideoCapture(self, source: Any) -> _FakeCapture:
        self.last_source = source
        return self._cap

    def cvtColor(self, frame: np.ndarray, code: int) -> np.ndarray:
        assert code == self.COLOR_BGR2RGB
        return np.ascontiguousarray(frame[:, :, ::-1])


def test_synthetic_sensor_lifecycle_and_streams() -> None:
    cfg = SensorConfig(
        backend="synthetic",
        width=64,
        height=48,
        fps=30,
        max_frames=3,
        extra={"include_ir": True, "include_depth": True},
    )
    closed_sensor = create_sensor(cfg)
    assert isinstance(closed_sensor, SensorBackend)
    assert not closed_sensor.is_open
    with pytest.raises(SensorError, match="not open"):
        closed_sensor.read()

    with open_sensor(cfg) as sensor:
        assert sensor.is_open
        assert sensor.capabilities.has_rgb is True
        assert sensor.capabilities.has_ir is True
        assert sensor.capabilities.has_depth is True
        frames = []
        while (frame := sensor.read()) is not None:
            frames.append(frame)

    assert not sensor.is_open
    assert sensor.read() is None
    assert len(frames) == 3

    timestamps = [f.timestamp_ms for f in frames]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == 3
    for idx, frame in enumerate(frames):
        assert frame.frame_index == idx
        assert frame.rgb is not None and frame.rgb.shape == (48, 64, 3)
        assert frame.rgb.dtype == np.uint8
        assert frame.ir is not None and frame.ir.shape == (48, 64)
        assert frame.depth is not None and frame.depth.shape == (48, 64)
        assert frame.metadata["mirror_hud"] is True


def test_webcam_sensor_unflipped_rgb_and_monotonic_clock() -> None:
    # Asymmetric BGR image: left column is pure red in BGR (0, 0, 255), right is blue (255, 0, 0).
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[:, 0] = (0, 0, 255)
    bgr[:, -1] = (255, 0, 0)

    cap = _FakeCapture([bgr, bgr])
    fake_cv2 = _FakeCV2(cap)
    cfg = SensorConfig(
        backend="webcam",
        camera_index=1,
        width=6,
        height=4,
        fps=30,
        mirror_hud=True,
    )

    sensor = WebcamSensor(cfg, cv2_module=fake_cv2, clock_ms=lambda: 1000)
    with sensor:
        f1 = sensor.read()
        f2 = sensor.read()
        f3 = sensor.read()

    assert fake_cv2.last_source == 1
    assert cap.released is True
    assert f1 is not None and f2 is not None and f3 is None
    assert f1.timestamp_ms == 1000
    assert f2.timestamp_ms == 1001  # Strictly monotonic even with stalled clock
    assert f1.rgb is not None
    # Verify BGR->RGB AND no horizontal flip!
    assert tuple(f1.rgb[0, 0]) == (255, 0, 0)
    assert tuple(f1.rgb[0, -1]) == (0, 0, 255)
    assert f1.metadata["mirror_hud"] is True
    assert f1.metadata["camera_index"] == 1


def test_webcam_sensor_open_failure_and_missing_cv2(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = _FakeCapture([], opened=False)
    fake_cv2 = _FakeCV2(cap)
    sensor = WebcamSensor(SensorConfig(camera_index=7), cv2_module=fake_cv2)
    with pytest.raises(SensorBackendUnavailableError, match="camera_index=7"):
        sensor.open()
    assert cap.released is True

    real_import = builtins.__import__

    def _block_cv2(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cv2":
            raise ImportError("mocked missing cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_cv2)
    missing_cv2_sensor = WebcamSensor(SensorConfig())
    with pytest.raises(SensorBackendUnavailableError, match=r"uv sync --extra vision"):
        missing_cv2_sensor.open()


def test_video_file_sensor_eof_loop_and_validation(tmp_path: Path) -> None:
    with pytest.raises(SensorError, match="video_path must be set"):
        VideoFileSensor(SensorConfig(backend="video", video_path="")).open()

    with pytest.raises(SensorError, match="not found"):
        VideoFileSensor(
            SensorConfig(backend="video", video_path=str(tmp_path / "missing.mp4"))
        ).open()

    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"placeholder")

    f0 = np.full((4, 6, 3), 10, dtype=np.uint8)
    f1 = np.full((4, 6, 3), 20, dtype=np.uint8)

    # Non-looping reaches EOF cleanly
    cap_once = _FakeCapture([f0, f1], msec_values=[0.0, 33.0])
    with VideoFileSensor(
        SensorConfig(backend="video", video_path=str(video_file), loop_video=False),
        cv2_module=_FakeCV2(cap_once),
    ) as sensor_once:
        out = [sensor_once.read(), sensor_once.read(), sensor_once.read()]
    assert out[0] is not None and out[1] is not None and out[2] is None
    assert out[1].timestamp_ms > out[0].timestamp_ms

    # Looping wraps frame 0 while keeping timestamps strictly monotonic
    cap_loop = _FakeCapture([f0, f1], msec_values=[0.0, 33.0])
    with VideoFileSensor(
        SensorConfig(
            backend="video",
            video_path=str(video_file),
            loop_video=True,
            max_frames=4,
        ),
        cv2_module=_FakeCV2(cap_loop),
    ) as sensor_loop:
        looped = []
        while (frame := sensor_loop.read()) is not None:
            looped.append(frame)

    assert len(looped) == 4
    ts = [frame.timestamp_ms for frame in looped]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))


class _DummyIRDepthSensor(IRDepthSensorBase):
    def __init__(self, frames: list[tuple[np.ndarray, np.ndarray]]) -> None:
        super().__init__(
            SensorConfig(backend="ir_depth", width=4, height=2, fps=30),
            clock_ms=lambda: 500,
        )
        self._frames = frames
        self._idx = 0
        self.device_open = False

    def _open_device(self) -> None:
        self.device_open = True
        self._idx = 0

    def _read_streams(self) -> tuple[None, np.ndarray, np.ndarray] | None:
        if self._idx >= len(self._frames):
            return None
        ir, depth = self._frames[self._idx]
        self._idx += 1
        return None, ir, depth

    def _close_device(self) -> None:
        self.device_open = False


def test_ir_depth_sensor_base_lifecycle_and_helpers() -> None:
    raw_ir = np.array([[0, 1000, 2000, 4000], [0, 2000, 3000, 4000]], dtype=np.uint16)
    raw_depth = np.array([[-10, 0, 500, 1200], [250, 750, 1000, 1500]], dtype=np.int16)

    sensor = _DummyIRDepthSensor([(raw_ir, raw_depth), (raw_ir, raw_depth)])
    with pytest.raises(SensorError, match="not open"):
        sensor.read()

    with sensor:
        assert sensor.device_open is True
        assert sensor.capabilities.has_ir is True
        assert sensor.capabilities.has_depth is True
        assert sensor.capabilities.has_rgb is False
        first = sensor.read()
        second = sensor.read()
        third = sensor.read()

    assert sensor.device_open is False
    assert first is not None and second is not None and third is None
    assert first.timestamp_ms == 500
    assert second.timestamp_ms == 501

    norm_ir = IRDepthSensorBase.normalize_ir_to_uint8(raw_ir)
    assert norm_ir.dtype == np.uint8
    assert norm_ir.min() == 0
    assert norm_ir.max() == 255

    const_ir = IRDepthSensorBase.normalize_ir_to_uint8(np.full((2, 2), 42, dtype=np.uint16))
    assert np.array_equal(const_ir, np.zeros((2, 2), dtype=np.uint8))

    meters = IRDepthSensorBase.depth_to_meters(raw_depth, depth_scale=0.001)
    assert meters.dtype == np.float32
    assert meters[0, 0] == pytest.approx(0.0)
    assert meters[0, 2] == pytest.approx(0.5)
    assert meters[1, 3] == pytest.approx(1.5)


def test_discover_cameras_linux_sysfs_and_v4l2_caps(tmp_path: Path) -> None:
    dev_dir = tmp_path / "dev"
    sysfs_dir = tmp_path / "sysfs"
    dev_dir.mkdir()
    sysfs_dir.mkdir()

    for name in ("video0", "video1", "video2", "video10", "null"):
        (dev_dir / name).write_text("", encoding="utf-8")

    (sysfs_dir / "video0").mkdir()
    (sysfs_dir / "video0" / "name").write_text("Dummy Metadata\n", encoding="utf-8")
    (sysfs_dir / "video2").mkdir()
    (sysfs_dir / "video2" / "name").write_text("Integrated Webcam\n", encoding="utf-8")

    caps_map = {
        dev_dir / "video0": ("MetaCard", False),
        dev_dir / "video2": ("WebcamCard", True),
        dev_dir / "video10": ("USB Cam", True),
    }

    devices = discover_cameras(
        dev_dir=dev_dir,
        sysfs_dir=sysfs_dir,
        query_caps_fn=lambda p: caps_map.get(p, (None, None)),
        access_fn=lambda p: p.name != "video1",
    )
    assert [d.index for d in devices] == [0, 1, 2, 10]
    assert devices[0] == CameraDeviceInfo(
        index=0,
        device_path=str(dev_dir / "video0"),
        name="Dummy Metadata",
        readable=True,
        is_capture=False,
    )
    assert devices[1] == CameraDeviceInfo(
        index=1,
        device_path=str(dev_dir / "video1"),
        name="",
        readable=False,
        is_capture=None,
    )
    assert devices[2].is_capture is True
    assert devices[2].name == "Integrated Webcam"
    assert devices[3].is_capture is True
    assert devices[3].name == "USB Cam"


def test_webcam_sensor_auto_fallback_and_actionable_diagnostics() -> None:
    frame_bgr = np.zeros((4, 6, 3), dtype=np.uint8)

    class _MultiIndexCV2:
        CAP_PROP_FRAME_WIDTH = 3
        CAP_PROP_FRAME_HEIGHT = 4
        CAP_PROP_FPS = 5
        COLOR_BGR2RGB = 4

        def __init__(self, openable: set[int]) -> None:
            self._openable = openable
            self.attempted: list[int] = []
            self.caps: list[_FakeCapture] = []

        def VideoCapture(self, source: Any) -> _FakeCapture:
            idx = int(source)
            self.attempted.append(idx)
            cap = _FakeCapture([frame_bgr], opened=(idx in self._openable))
            self.caps.append(cap)
            return cap

        def cvtColor(self, frame: np.ndarray, code: int) -> np.ndarray:
            del code
            return np.ascontiguousarray(frame[:, :, ::-1])

    discovered = (
        CameraDeviceInfo(index=0, device_path="/dev/video0", name="Meta", is_capture=False),
        CameraDeviceInfo(index=1, device_path="/dev/video1", name="Codec", is_capture=False),
        CameraDeviceInfo(index=2, device_path="/dev/video2", name="USB Cam", is_capture=True),
    )

    # Case 1: index 0 fails, index 1 is non-capture (skipped), index 2 opens cleanly.
    cv2_ok = _MultiIndexCV2({2})
    sensor = WebcamSensor(
        SensorConfig(camera_index=0, auto_fallback_camera=True),
        cv2_module=cv2_ok,
        clock_ms=lambda: 100,
        discover_cameras_fn=lambda: discovered,
    )
    with sensor:
        frame = sensor.read()
    assert cv2_ok.attempted == [0, 2]
    assert cv2_ok.caps[0].released is True
    assert frame is not None and frame.metadata["camera_index"] == 2

    # Case 2: auto_fallback_camera=False never probes index 2 and gives actionable error.
    cv2_strict = _MultiIndexCV2({2})
    strict_sensor = WebcamSensor(
        SensorConfig(camera_index=0, auto_fallback_camera=False),
        cv2_module=cv2_strict,
        discover_cameras_fn=lambda: discovered,
    )
    with pytest.raises(SensorBackendUnavailableError) as exc_info:
        strict_sensor.open()
    assert cv2_strict.attempted == [0]
    msg = str(exc_info.value)
    assert msg.startswith("Failed to open webcam at camera_index=0.")
    assert "/dev/video2" in msg
    assert "--video" in msg

    # Case 3: unreadable /dev/video0 surfaces Linux 'video' group permission hint.
    cv2_perm = _MultiIndexCV2(set())
    perm_sensor = WebcamSensor(
        SensorConfig(camera_index=0),
        cv2_module=cv2_perm,
        discover_cameras_fn=lambda: (
            CameraDeviceInfo(index=0, device_path="/dev/video0", readable=False),
        ),
    )
    with pytest.raises(SensorBackendUnavailableError, match=r"usermod -aG video"):
        perm_sensor.open()

