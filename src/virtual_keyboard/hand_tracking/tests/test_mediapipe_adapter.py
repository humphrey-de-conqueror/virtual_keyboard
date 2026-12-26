"""Unit and optional real-SDK smoke tests for MediaPipeHandTracker and model cache."""

from __future__ import annotations

import builtins
import io
import types
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from virtual_keyboard.hand_tracking.api import (
    LANDMARK_COUNT,
    Handedness,
    HandTrackerUnavailableError,
    HandTrackingError,
    TrackerConfig,
    ensure_hand_landmarker_model,
)
from virtual_keyboard.hand_tracking.infrastructure import MediaPipeHandTracker
from virtual_keyboard.sensing.api import SensorConfig, SensorFrame, open_sensor


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class _FakeCategory:
    def __init__(self, category_name: str, score: float) -> None:
        self.category_name = category_name
        self.score = score


class _FakeResult:
    def __init__(self) -> None:
        self.hand_landmarks = [
            [_FakeLandmark(i * 0.01, i * 0.02, -0.001 * i) for i in range(LANDMARK_COUNT)],
            [
                _FakeLandmark(0.5 + i * 0.01, 0.3 + i * 0.01, 0.001 * i)
                for i in range(LANDMARK_COUNT)
            ],
        ]
        self.hand_world_landmarks = [
            [_FakeLandmark(i * 0.002, 0.01, -0.02) for i in range(LANDMARK_COUNT)],
            [],
        ]
        self.handedness = [
            [_FakeCategory("Left", 0.91)],
            [_FakeCategory("Right", 0.87)],
        ]


def _make_fake_mediapipe(*, fail_gpu: bool = False) -> tuple[Any, dict[str, Any]]:
    state: dict[str, Any] = {"delegates": [], "calls": [], "closed": False}

    class FakeImageFormat:
        SRGB = "SRGB"

    class FakeImage:
        def __init__(self, image_format: Any, data: np.ndarray) -> None:
            self.image_format = image_format
            self.data = data

    class FakeDelegate:
        CPU = "CPU"
        GPU = "GPU"

    class FakeBaseOptions:
        Delegate = FakeDelegate

        def __init__(self, model_asset_path: str, delegate: str = "CPU") -> None:
            self.model_asset_path = model_asset_path
            self.delegate = delegate

    class FakeRunningMode:
        VIDEO = "VIDEO"

    class FakeHandLandmarkerOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLandmarker:
        def detect_for_video(self, mp_image: FakeImage, timestamp_ms: int) -> _FakeResult:
            state["calls"].append((mp_image, timestamp_ms))
            return _FakeResult()

        def close(self) -> None:
            state["closed"] = True

    class FakeHandLandmarker:
        @staticmethod
        def create_from_options(options: FakeHandLandmarkerOptions) -> FakeLandmarker:
            delegate = options.kwargs["base_options"].delegate
            state["delegates"].append(delegate)
            if fail_gpu and delegate == FakeDelegate.GPU:
                raise RuntimeError("GPU delegate unavailable")
            return FakeLandmarker()

    mp_mod = types.SimpleNamespace(
        Image=FakeImage,
        ImageFormat=FakeImageFormat,
        tasks=types.SimpleNamespace(
            BaseOptions=FakeBaseOptions,
            vision=types.SimpleNamespace(
                HandLandmarker=FakeHandLandmarker,
                HandLandmarkerOptions=FakeHandLandmarkerOptions,
                RunningMode=FakeRunningMode,
            ),
        ),
    )
    return mp_mod, state


def test_model_cache_explicit_cached_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "custom.task"
    model_file.write_bytes(b"x" * 2048)
    assert ensure_hand_landmarker_model(model_file) == model_file

    with pytest.raises(HandTrackerUnavailableError, match="does not exist"):
        ensure_hand_landmarker_model(tmp_path / "missing.task")

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("VIRTUAL_KEYBOARD_CACHE_DIR", str(cache_dir))

    with pytest.raises(HandTrackerUnavailableError, match="auto_download is disabled"):
        ensure_hand_landmarker_model(auto_download=False)

    cached = cache_dir / "hand_landmarker.task"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"m" * 2048)
    assert ensure_hand_landmarker_model(auto_download=False) == cached


def test_model_cache_atomic_download_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "dl_cache"
    monkeypatch.setenv("VIRTUAL_KEYBOARD_CACHE_DIR", str(cache_dir))

    def _fake_urlopen_fail(url: str, timeout: float) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_fail)
    with pytest.raises(HandTrackerUnavailableError, match="Failed to download"):
        ensure_hand_landmarker_model(urls=("https://example.invalid/model.task",))
    assert not (cache_dir / "hand_landmarker.task.tmp").exists()

    def _fake_urlopen_ok(url: str, timeout: float) -> io.BytesIO:
        return io.BytesIO(b"z" * 2048)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_ok)
    resolved = ensure_hand_landmarker_model(urls=("https://example.invalid/model.task",))
    assert resolved == cache_dir / "hand_landmarker.task"
    assert resolved.stat().st_size == 2048
    assert not (cache_dir / "hand_landmarker.task.tmp").exists()


def test_mediapipe_adapter_gpu_fallback_unflipped_rgb_and_monotonic_ts(tmp_path: Path) -> None:
    model_file = tmp_path / "hand_landmarker.task"
    model_file.write_bytes(b"m" * 2048)

    fake_mp, state = _make_fake_mediapipe(fail_gpu=True)
    cfg = TrackerConfig(backend="mediapipe", delegate="gpu", model_path=str(model_file))

    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[:, 0] = (255, 0, 0)
    rgb[:, -1] = (0, 0, 255)
    frame1 = SensorFrame(timestamp_ms=100, width=6, height=4, rgb=rgb)
    frame2 = SensorFrame(timestamp_ms=100, width=6, height=4, rgb=rgb)

    with MediaPipeHandTracker(cfg, mp_module=fake_mp) as tracker:
        obs1 = tracker.process(frame1)
        obs2 = tracker.process(frame2)
        assert tracker.active_delegate == "cpu"

    assert state["delegates"] == ["GPU", "CPU"]
    assert state["closed"] is True
    assert len(state["calls"]) == 2
    img0, ts0 = state["calls"][0]
    _, ts1 = state["calls"][1]
    assert img0.image_format == "SRGB"
    # Verify frame was passed unflipped to preserve anatomical handedness.
    assert tuple(img0.data[0, 0]) == (255, 0, 0)
    assert tuple(img0.data[0, -1]) == (0, 0, 255)
    assert ts0 == 100
    assert ts1 == 101

    assert len(obs1) == 2
    assert obs1[0].handedness == Handedness.LEFT
    assert obs1[0].confidence == pytest.approx(0.91)
    assert len(obs1[0].landmarks_world) == LANDMARK_COUNT
    assert obs1[1].handedness == Handedness.RIGHT
    assert obs1[1].landmarks_world == ()
    assert obs2[0].timestamp_ms == 101


def test_mediapipe_adapter_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = MediaPipeHandTracker(TrackerConfig())
    ir_only_frame = SensorFrame(
        timestamp_ms=0, width=4, height=4, ir=np.zeros((4, 4), dtype=np.uint8)
    )
    with pytest.raises(HandTrackingError, match="requires SensorFrame.rgb"):
        tracker.process(ir_only_frame)

    real_import = builtins.__import__

    def _block_mediapipe(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mediapipe" or name.startswith("mediapipe."):
            raise ImportError("mocked missing mediapipe")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mediapipe)
    rgb_frame = SensorFrame(
        timestamp_ms=0, width=4, height=4, rgb=np.zeros((4, 4, 3), dtype=np.uint8)
    )
    with pytest.raises(HandTrackerUnavailableError, match=r"uv sync --extra vision"):
        MediaPipeHandTracker(TrackerConfig()).process(rgb_frame)


def test_mediapipe_real_sdk_smoke() -> None:
    mp = pytest.importorskip("mediapipe")
    from virtual_keyboard.hand_tracking.infrastructure.mediapipe_adapter import (
        _resolve_tasks_namespaces,
    )

    base_options_cls, vision_ns = _resolve_tasks_namespaces(mp)
    assert base_options_cls is not None
    assert hasattr(vision_ns, "HandLandmarker")
    assert hasattr(vision_ns, "HandLandmarkerOptions")
    assert hasattr(vision_ns, "RunningMode")
    assert hasattr(vision_ns.RunningMode, "VIDEO")

    cfg = SensorConfig(backend="synthetic", width=64, height=48, max_frames=1)
    with open_sensor(cfg) as sensor:
        frame = sensor.read()
    assert frame is not None and frame.rgb is not None
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.rgb)
    assert mp_image is not None

    try:
        model_path = ensure_hand_landmarker_model(auto_download=True, timeout_s=15.0)
    except HandTrackerUnavailableError:
        pytest.skip("hand_landmarker.task could not be downloaded in this environment")

    with MediaPipeHandTracker(
        TrackerConfig(backend="mediapipe", model_path=str(model_path), auto_download_model=False)
    ) as tracker:
        result = tracker.process(frame)
    assert isinstance(result, list)
