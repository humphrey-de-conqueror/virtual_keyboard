"""Deterministic replay hand tracker for offline testing and headless demos."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from virtual_keyboard.hand_tracking.api.contracts import (
    HandObservation,
    HandTracker,
    TrackerConfig,
)
from virtual_keyboard.sensing.api import SensorFrame

ObservationProvider = Callable[[SensorFrame], Sequence[HandObservation]]


class ReplayHandTracker:
    """Returns scripted or generated ``HandObservation`` frames without any ML SDK."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        *,
        frames: Sequence[Sequence[HandObservation]] | None = None,
        provider: ObservationProvider | None = None,
    ) -> None:
        self._config = config or TrackerConfig(backend="replay")
        self._frames = list(frames) if frames is not None else None
        self._provider = provider
        self._index = 0

    def process(self, frame: SensorFrame) -> list[HandObservation]:
        if self._provider is not None:
            return list(self._provider(frame))
        if self._frames is not None and self._index < len(self._frames):
            out = list(self._frames[self._index])
            self._index += 1
            return out
        return []

    def close(self) -> None:
        self._index = 0

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
