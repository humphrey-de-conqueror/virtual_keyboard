"""Monotonic timestamp helper shared by sensing adapters."""

from __future__ import annotations


class MonotonicTimestampClock:
    """Guarantees strictly monotonically increasing millisecond timestamps."""

    def __init__(self) -> None:
        self._last_ts_ms: int | None = None

    def next_ms(self, candidate_ms: int) -> int:
        ts = max(0, int(candidate_ms))
        if self._last_ts_ms is not None and ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def reset(self) -> None:
        self._last_ts_ms = None
