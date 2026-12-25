"""Adaptive One Euro Filter (Casiez et al., 2012) for low-latency landmark smoothing."""

from __future__ import annotations

import math

from virtual_keyboard.hand_tracking.api.contracts import Point3D


def _smoothing_factor(dt: float, cutoff_hz: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


def _exponential_smoothing(alpha: float, value: float, prev: float) -> float:
    return alpha * value + (1.0 - alpha) * prev


class OneEuroFilter:
    """1D speed-adaptive low-pass filter minimizing jitter while preserving responsiveness."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be > 0, got {min_cutoff}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be > 0, got {d_cutoff}")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._last_time_s: float | None = None
        self._last_value: float | None = None
        self._last_derivative: float = 0.0

    def filter(self, value: float, timestamp_s: float) -> float:
        x = float(value)
        t = float(timestamp_s)
        if self._last_time_s is None or self._last_value is None:
            self._last_time_s = t
            self._last_value = x
            self._last_derivative = 0.0
            return x

        dt = t - self._last_time_s
        if dt <= 0.0:
            return self._last_value

        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._last_value) / dt
        edx = _exponential_smoothing(alpha_d, dx, self._last_derivative)

        cutoff = self.min_cutoff + self.beta * abs(edx)
        alpha = _smoothing_factor(dt, cutoff)
        filtered = _exponential_smoothing(alpha, x, self._last_value)

        self._last_time_s = t
        self._last_value = filtered
        self._last_derivative = edx
        return filtered

    def reset(self) -> None:
        self._last_time_s = None
        self._last_value = None
        self._last_derivative = 0.0


class OneEuroFilter3D:
    """Three-axis One Euro Filter for ``Point3D`` coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fz = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def filter(self, point: Point3D, timestamp_s: float) -> Point3D:
        return Point3D(
            x=self._fx.filter(point.x, timestamp_s),
            y=self._fy.filter(point.y, timestamp_s),
            z=self._fz.filter(point.z, timestamp_s),
        )

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._fz.reset()
