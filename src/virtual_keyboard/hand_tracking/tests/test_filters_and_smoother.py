"""Unit tests for OneEuroFilter, OneEuroFilter3D, and HandSmoother."""

from __future__ import annotations

import numpy as np
import pytest

from virtual_keyboard.hand_tracking.api import (
    LANDMARK_COUNT,
    FilterConfig,
    Handedness,
    HandObservation,
    Point3D,
    create_hand_smoother,
)
from virtual_keyboard.hand_tracking.entities import OneEuroFilter, OneEuroFilter3D


def _make_hand(
    handedness: Handedness,
    base_x: float,
    base_y: float,
    timestamp_ms: int,
    *,
    include_world: bool = True,
) -> HandObservation:
    lms = tuple(
        Point3D(x=base_x + i * 0.005, y=base_y + i * 0.002, z=0.001 * i)
        for i in range(LANDMARK_COUNT)
    )
    world = (
        tuple(
            Point3D(x=base_x * 0.1 + i * 0.002, y=base_y * 0.1, z=-0.01)
            for i in range(LANDMARK_COUNT)
        )
        if include_world
        else ()
    )
    return HandObservation(
        handedness=handedness,
        landmarks_image=lms,
        landmarks_world=world,
        confidence=0.95,
        timestamp_ms=timestamp_ms,
    )


def test_one_euro_filter_attenuates_jitter_and_tracks_step() -> None:
    rng = np.random.default_rng(42)
    noisy = 0.5 + rng.normal(0.0, 0.02, size=120)
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    filtered = [flt.filter(float(v), idx / 30.0) for idx, v in enumerate(noisy)]

    # Stationary jitter should drop significantly after warm-up.
    assert np.std(filtered[20:]) < np.std(noisy[20:]) * 0.5

    # Fast step should converge quickly without getting stuck.
    step_flt = OneEuroFilter(min_cutoff=1.5, beta=0.5, d_cutoff=1.0)
    t = 0.0
    for _ in range(10):
        step_flt.filter(0.0, t)
        t += 1.0 / 30.0
    last = 0.0
    for _ in range(15):
        last = step_flt.filter(1.0, t)
        t += 1.0 / 30.0
    assert last > 0.95


def test_one_euro_filter_non_monotonic_timestamp_and_reset() -> None:
    flt = OneEuroFilter(min_cutoff=1.5, beta=0.02, d_cutoff=1.0)
    assert flt.filter(0.25, 1.0) == pytest.approx(0.25)
    # Duplicate and backward timestamps should safely hold previous value.
    assert flt.filter(0.99, 1.0) == pytest.approx(0.25)
    assert flt.filter(0.99, 0.5) == pytest.approx(0.25)

    flt.reset()
    assert flt.filter(0.8, 0.1) == pytest.approx(0.8)

    f3 = OneEuroFilter3D()
    p = f3.filter(Point3D(0.1, 0.2, 0.3), 0.0)
    assert p == Point3D(0.1, 0.2, 0.3)
    f3.reset()
    assert f3.filter(Point3D(0.9, 0.8, 0.7), 0.0) == Point3D(0.9, 0.8, 0.7)


def test_hand_smoother_separates_hands_and_resets_after_loss() -> None:
    smoother = create_hand_smoother(
        FilterConfig(min_cutoff=1.0, beta=0.01, d_cutoff=1.0, lost_reset_ms=300)
    )
    left_a = _make_hand(Handedness.LEFT, 0.1, 0.2, timestamp_ms=0)
    right_a = _make_hand(Handedness.RIGHT, 0.8, 0.7, timestamp_ms=0)
    out0 = smoother.smooth([left_a, right_a], timestamp_ms=0)
    assert out0[0].landmarks_image[0] == left_a.landmarks_image[0]
    assert out0[1].landmarks_image[0] == right_a.landmarks_image[0]

    # Small gap smooths toward new position rather than snapping immediately.
    left_b = _make_hand(Handedness.LEFT, 0.5, 0.2, timestamp_ms=33)
    right_b = _make_hand(Handedness.RIGHT, 0.8, 0.7, timestamp_ms=33)
    out1 = smoother.smooth([left_b, right_b], timestamp_ms=33)
    assert 0.1 < out1[0].landmarks_image[0].x < 0.5
    assert out1[1].landmarks_image[0].x == pytest.approx(0.8)
    assert len(out1[0].landmarks_world) == LANDMARK_COUNT

    # Loss > lost_reset_ms resets ONLY the vanished hand so it snaps cleanly on re-entry.
    left_reenter = _make_hand(Handedness.LEFT, 0.9, 0.9, timestamp_ms=400, include_world=False)
    out2 = smoother.smooth([left_reenter], timestamp_ms=400)
    assert out2[0].landmarks_image[0] == left_reenter.landmarks_image[0]
    assert out2[0].landmarks_world == ()


def test_hand_smoother_disabled_passthrough() -> None:
    smoother = create_hand_smoother(FilterConfig(enabled=False))
    h0 = _make_hand(Handedness.LEFT, 0.1, 0.2, timestamp_ms=0)
    h1 = _make_hand(Handedness.LEFT, 0.9, 0.8, timestamp_ms=16)
    assert smoother.smooth([h0], timestamp_ms=0) == [h0]
    assert smoother.smooth([h1], timestamp_ms=16) == [h1]
