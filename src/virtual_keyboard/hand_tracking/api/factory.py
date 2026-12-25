"""Registry and factory helpers for hand trackers and temporal smoothers."""

from __future__ import annotations

from collections.abc import Callable

from virtual_keyboard.hand_tracking.api.contracts import (
    FilterConfig,
    HandSmootherProtocol,
    HandTracker,
    HandTrackerUnavailableError,
    TrackerConfig,
)
from virtual_keyboard.hand_tracking.entities import HandSmoother
from virtual_keyboard.hand_tracking.infrastructure import (
    MediaPipeHandTracker,
    ReplayHandTracker,
)

HandTrackerFactory = Callable[[TrackerConfig], HandTracker]

_TRACKER_REGISTRY: dict[str, HandTrackerFactory] = {
    "mediapipe": MediaPipeHandTracker,
    "replay": ReplayHandTracker,
}


def list_hand_trackers() -> tuple[str, ...]:
    """Return sorted names of all registered hand tracker backends."""
    return tuple(sorted(_TRACKER_REGISTRY))


def register_hand_tracker(
    name: str,
    factory: HandTrackerFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom hand tracker factory (e.g. Ultraleap direct 3D SDK)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Hand tracker name must be a non-empty string")
    if key in _TRACKER_REGISTRY and not overwrite:
        raise ValueError(
            f"Hand tracker '{key}' is already registered; pass overwrite=True to replace it"
        )
    _TRACKER_REGISTRY[key] = factory


def create_hand_tracker(config: TrackerConfig | None = None) -> HandTracker:
    """Instantiate a hand tracker backend matching ``config.backend``."""
    cfg = config or TrackerConfig()
    key = cfg.backend.strip().lower()
    factory = _TRACKER_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_hand_trackers())
        raise HandTrackerUnavailableError(
            f"Unknown hand tracker backend '{cfg.backend}'. Available backends: {available}"
        )
    return factory(cfg)


def create_hand_smoother(config: FilterConfig | None = None) -> HandSmootherProtocol:
    """Create a temporal ``HandSmoother`` configured by ``FilterConfig``."""
    return HandSmoother(config)
