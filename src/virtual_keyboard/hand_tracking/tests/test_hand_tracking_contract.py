"""Contract tests verifying hand_tracking metadata.json exports, DTOs, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from virtual_keyboard.hand_tracking import api
from virtual_keyboard.hand_tracking.api import (
    LANDMARK_COUNT,
    FilterConfig,
    Finger,
    Handedness,
    HandObservation,
    HandTracker,
    HandTrackerUnavailableError,
    Point3D,
    TrackerConfig,
    create_hand_smoother,
    create_hand_tracker,
    list_hand_trackers,
    register_hand_tracker,
)
from virtual_keyboard.hand_tracking.api import factory as ht_factory
from virtual_keyboard.sensing.api import SensorConfig, open_sensor


def _make_landmarks(offset: float = 0.0) -> tuple[Point3D, ...]:
    return tuple(Point3D(x=offset + i * 0.01, y=0.2 + i * 0.005, z=-0.01 * i) for i in range(21))


def test_metadata_exports_match_api() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["name"] == "hand_tracking"
    assert isinstance(meta["version"], str) and meta["version"]
    assert meta["deployment"]["mode"] in {"local", "network", "embedded"}
    assert meta["dependencies"] == {"sensing": ["SensorFrame"]}

    exports = meta["exports"]
    for group in ("commands", "queries", "events"):
        for symbol in exports.get(group, []):
            assert hasattr(api, symbol), f"metadata.json export '{symbol}' missing from api"
            assert symbol in api.__all__, f"metadata.json export '{symbol}' missing from __all__"
            assert callable(getattr(api, symbol)), f"api.{symbol} must be callable"


def test_default_trackers_and_registry_lifecycle() -> None:
    assert list_hand_trackers() == ("mediapipe", "replay")
    assert isinstance(create_hand_tracker(TrackerConfig(backend="replay")), HandTracker)
    assert create_hand_smoother() is not None

    with pytest.raises(HandTrackerUnavailableError, match="ultraleap"):
        create_hand_tracker(TrackerConfig(backend="ultraleap"))

    custom_name = "test_ultraleap_stub"
    original = dict(ht_factory._TRACKER_REGISTRY)
    try:
        register_hand_tracker(
            custom_name, lambda cfg: create_hand_tracker(TrackerConfig(backend="replay"))
        )
        assert custom_name in list_hand_trackers()
        assert isinstance(create_hand_tracker(TrackerConfig(backend=custom_name)), HandTracker)

        with pytest.raises(ValueError, match="already registered"):
            register_hand_tracker(
                custom_name, lambda cfg: create_hand_tracker(TrackerConfig(backend="replay"))
            )

        register_hand_tracker(
            custom_name,
            lambda cfg: create_hand_tracker(TrackerConfig(backend="replay")),
            overwrite=True,
        )
    finally:
        ht_factory._TRACKER_REGISTRY.clear()
        ht_factory._TRACKER_REGISTRY.update(original)


def test_point3d_and_hand_observation_helpers_and_validation() -> None:
    p1 = Point3D(0.2, 0.3, 0.0)
    p2 = Point3D(0.5, 0.7, 0.0)
    assert p1.distance_2d(p2) == pytest.approx(0.5)
    assert p1.distance_3d(Point3D(0.2, 0.3, 0.4)) == pytest.approx(0.4)
    assert p1.mirrored_x() == Point3D(0.8, 0.3, 0.0)

    lms = _make_landmarks()
    obs = HandObservation(
        handedness=Handedness.LEFT,
        landmarks_image=lms,
        landmarks_world=lms,
        confidence=0.92,
        timestamp_ms=100,
    )
    assert len(obs.landmarks_image) == LANDMARK_COUNT
    assert obs.fingertip(Finger.INDEX) == lms[8]
    assert obs.palm_scale() == pytest.approx(lms[0].distance_2d(lms[9]))

    with pytest.raises(ValueError, match="landmarks_image"):
        HandObservation(handedness=Handedness.LEFT, landmarks_image=lms[:5])
    with pytest.raises(ValueError, match="landmarks_world"):
        HandObservation(
            handedness=Handedness.LEFT,
            landmarks_image=lms,
            landmarks_world=lms[:3],
        )
    with pytest.raises(ValueError, match="confidence"):
        HandObservation(handedness=Handedness.LEFT, landmarks_image=lms, confidence=1.2)
    with pytest.raises(ValueError, match="timestamp_ms"):
        HandObservation(handedness=Handedness.LEFT, landmarks_image=lms, timestamp_ms=-5)


def test_config_validation_and_replay_tracker() -> None:
    assert TrackerConfig(delegate="GPU").delegate == "gpu"
    with pytest.raises(ValueError, match="num_hands"):
        TrackerConfig(num_hands=0)
    with pytest.raises(ValueError, match="delegate"):
        TrackerConfig(delegate="tpu")
    with pytest.raises(ValueError, match="min_detection_confidence"):
        TrackerConfig(min_detection_confidence=-0.1)

    with pytest.raises(ValueError, match="min_cutoff"):
        FilterConfig(min_cutoff=0.0)
    with pytest.raises(ValueError, match="beta"):
        FilterConfig(beta=-0.1)
    with pytest.raises(ValueError, match="d_cutoff"):
        FilterConfig(d_cutoff=0.0)
    with pytest.raises(ValueError, match="lost_reset_ms"):
        FilterConfig(lost_reset_ms=-1)

    with (
        open_sensor(SensorConfig(backend="synthetic", width=32, height=24, max_frames=1)) as sensor,
        create_hand_tracker(TrackerConfig(backend="replay")) as tracker,
    ):
        frame = sensor.read()
        assert frame is not None
        assert tracker.process(frame) == []
