"""Per-hand temporal smoother with automatic reset on hand-tracking loss."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from virtual_keyboard.hand_tracking.api.contracts import (
    LANDMARK_COUNT,
    FilterConfig,
    Handedness,
    HandObservation,
)
from virtual_keyboard.hand_tracking.entities.one_euro_filter import OneEuroFilter3D

HandKey = tuple[Handedness, int]


def _make_bank(cfg: FilterConfig) -> list[OneEuroFilter3D]:
    return [
        OneEuroFilter3D(
            min_cutoff=cfg.min_cutoff,
            beta=cfg.beta,
            d_cutoff=cfg.d_cutoff,
        )
        for _ in range(LANDMARK_COUNT)
    ]


@dataclass
class _HandFilterState:
    image_filters: list[OneEuroFilter3D]
    world_filters: list[OneEuroFilter3D] = field(default_factory=list)
    last_seen_ms: int | None = None

    def reset(self) -> None:
        for flt in self.image_filters:
            flt.reset()
        for flt in self.world_filters:
            flt.reset()
        self.last_seen_ms = None


class HandSmoother:
    """Smooths 21 image and world landmarks per hand using One Euro Filters."""

    def __init__(self, config: FilterConfig | None = None) -> None:
        self._config = config or FilterConfig()
        self._states: dict[HandKey, _HandFilterState] = {}

    def smooth(
        self, hands: Sequence[HandObservation], timestamp_ms: int
    ) -> list[HandObservation]:
        if not self._config.enabled:
            return list(hands)

        timestamp_s = timestamp_ms / 1000.0
        counts: dict[Handedness, int] = {}
        smoothed: list[HandObservation] = []

        for hand in hands:
            occ = counts.get(hand.handedness, 0)
            counts[hand.handedness] = occ + 1
            key: HandKey = (hand.handedness, occ)

            state = self._states.get(key)
            if state is None:
                state = _HandFilterState(
                    image_filters=_make_bank(self._config),
                    world_filters=_make_bank(self._config),
                )
                self._states[key] = state
            elif state.last_seen_ms is not None and (
                timestamp_ms < state.last_seen_ms
                or (timestamp_ms - state.last_seen_ms) > self._config.lost_reset_ms
            ):
                state.reset()

            smooth_image = tuple(
                flt.filter(pt, timestamp_s)
                for flt, pt in zip(state.image_filters, hand.landmarks_image, strict=True)
            )
            if hand.landmarks_world:
                smooth_world = tuple(
                    flt.filter(pt, timestamp_s)
                    for flt, pt in zip(state.world_filters, hand.landmarks_world, strict=True)
                )
            else:
                for flt in state.world_filters:
                    flt.reset()
                smooth_world = ()

            state.last_seen_ms = timestamp_ms
            smoothed.append(
                HandObservation(
                    handedness=hand.handedness,
                    landmarks_image=smooth_image,
                    landmarks_world=smooth_world,
                    confidence=hand.confidence,
                    timestamp_ms=hand.timestamp_ms,
                )
            )

        return smoothed

    def reset(self) -> None:
        self._states.clear()
