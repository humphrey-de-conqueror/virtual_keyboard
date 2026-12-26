"""Palm-compensated 10-finger strike detector with PIP flexion and refractory lockout."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from virtual_keyboard.hand_tracking.api import Finger, Handedness, HandObservation
from virtual_keyboard.typing_engine.api.contracts import AirTouchConfig
from virtual_keyboard.typing_engine.entities.calibration import (
    compute_pip_flexion_deg,
    palm_centroid_hud,
)

HandKey = tuple[Handedness, int]
_MAX_DT_S = 0.5
_FLEX_WINDOW_MS = 250
_FLEX_MAX_SAMPLES = 8


@dataclass(frozen=True)
class StrikeImpulse:
    """Detected intentional finger tap impulse."""

    handedness: Handedness
    finger: Finger
    timestamp_ms: int
    comp_velocity: float
    flexion_delta_deg: float
    confidence: float


@dataclass
class _HandHistory:
    timestamp_ms: int
    palm_center: tuple[float, float]
    tip_y: dict[Finger, float]


class TenFingerStrikeDetector:
    """Detects individual finger strikes while rejecting whole-hand downward motion."""

    def __init__(
        self,
        config: AirTouchConfig,
        *,
        mirror_hud: bool = True,
        min_palm_scale: float = 1e-4,
    ) -> None:
        self._config = config
        self._mirror_hud = mirror_hud
        self._min_palm_scale = min_palm_scale
        self._history: dict[HandKey, _HandHistory] = {}
        self._flex_hist: dict[tuple[HandKey, Finger], deque[tuple[int, float]]] = {}
        self._last_strike_ms: dict[tuple[HandKey, Finger], int] = {}

    def reset(self) -> None:
        self._history.clear()
        self._flex_hist.clear()
        self._last_strike_ms.clear()

    def detect(
        self,
        hands: Sequence[HandObservation],
        timestamp_ms: int,
        neutral_angle_fn: Callable[[Handedness, Finger], float | None],
    ) -> list[StrikeImpulse]:
        ts_ms = max(0, int(timestamp_ms))
        counts: dict[Handedness, int] = {}
        active_keys: set[HandKey] = set()
        impulses: list[StrikeImpulse] = []

        for hand in hands:
            occ = counts.get(hand.handedness, 0)
            counts[hand.handedness] = occ + 1
            hand_key: HandKey = (hand.handedness, occ)
            active_keys.add(hand_key)

            scale = hand.palm_scale()
            if scale < self._min_palm_scale:
                continue

            cur_palm = palm_centroid_hud(hand, mirror_hud=self._mirror_hud)
            cur_tips_y = {finger: hand.fingertip(finger).y for finger in Finger}
            prev = self._history.get(hand_key)
            self._history[hand_key] = _HandHistory(
                timestamp_ms=ts_ms,
                palm_center=cur_palm,
                tip_y=cur_tips_y,
            )

            dt_s = (ts_ms - prev.timestamp_ms) / 1000.0 if prev is not None else 0.0
            can_score = prev is not None and 0.0 < dt_s <= _MAX_DT_S

            best_candidate: tuple[float, StrikeImpulse] | None = None
            for finger in Finger:
                cur_flex = compute_pip_flexion_deg(hand, finger)
                hist_key = (hand_key, finger)
                hist = self._flex_hist.get(hist_key)
                if hist is None:
                    hist = deque(maxlen=_FLEX_MAX_SAMPLES)
                    self._flex_hist[hist_key] = hist

                # Prune stale flexion samples before computing baseline.
                while hist and (ts_ms < hist[0][0] or (ts_ms - hist[0][0]) > _FLEX_WINDOW_MS):
                    hist.popleft()

                neutral = neutral_angle_fn(hand.handedness, finger)
                baseline_candidates = [val for _, val in hist]
                if neutral is not None:
                    baseline_candidates.append(neutral)
                baseline_flex = min(baseline_candidates) if baseline_candidates else cur_flex
                hist.append((ts_ms, cur_flex))

                if not can_score or prev is None:
                    continue

                rel_dy = (cur_tips_y[finger] - prev.tip_y[finger]) - (
                    cur_palm[1] - prev.palm_center[1]
                )
                comp_vel = (rel_dy / scale) / dt_s
                flex_delta = cur_flex - baseline_flex

                last_ts = self._last_strike_ms.get(hist_key)
                if last_ts is not None and 0 <= (ts_ms - last_ts) < self._config.refractory_ms:
                    continue

                if finger == Finger.THUMB:
                    vel_ok = comp_vel >= self._config.thumb_space_vel_threshold
                    flex_ok = flex_delta >= self._config.flexion_delta_deg * 0.5
                else:
                    vel_ok = comp_vel >= self._config.strike_vel_threshold
                    flex_ok = flex_delta >= self._config.flexion_delta_deg

                if vel_ok and flex_ok:
                    strength = comp_vel + (flex_delta / 45.0)
                    conf = max(0.0, min(1.0, hand.confidence))
                    impulse = StrikeImpulse(
                        handedness=hand.handedness,
                        finger=finger,
                        timestamp_ms=ts_ms,
                        comp_velocity=comp_vel,
                        flexion_delta_deg=flex_delta,
                        confidence=conf,
                    )
                    if best_candidate is None or strength > best_candidate[0]:
                        best_candidate = (strength, impulse)

            if best_candidate is not None:
                chosen = best_candidate[1]
                self._last_strike_ms[(hand_key, chosen.finger)] = ts_ms
                impulses.append(chosen)

        # Drop state for hands that left the frame.
        stale_hands = [k for k in self._history if k not in active_keys]
        for k in stale_hands:
            del self._history[k]
        stale_flex = [k for k in self._flex_hist if k[0] not in active_keys]
        for k in stale_flex:
            del self._flex_hist[k]
        stale_lock = [k for k in self._last_strike_ms if k[0] not in active_keys]
        for k in stale_lock:
            del self._last_strike_ms[k]

        return impulses
