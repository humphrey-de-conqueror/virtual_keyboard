"""Palm-anchored home-row calibration and drift adaptation for Phase 2 air touch."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from virtual_keyboard.hand_tracking.api import (
    FINGER_JOINT_INDICES,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    WRIST,
    Finger,
    Handedness,
    HandObservation,
)
from virtual_keyboard.keyboard_layout.api import KeyboardLayout
from virtual_keyboard.typing_engine.api.contracts import AirTouchConfig

_PALM_INDICES = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
_REACH_PALM_SCALES_PER_KEY = 0.25


def palm_centroid_hud(hand: HandObservation, *, mirror_hud: bool) -> tuple[float, float]:
    """Compute palm centroid in normalized HUD coordinates."""
    pts = hand.landmarks_image
    sx = 0.0
    sy = 0.0
    for idx in _PALM_INDICES:
        pt = pts[idx]
        sx += (1.0 - pt.x) if mirror_hud else pt.x
        sy += pt.y
    inv = 1.0 / len(_PALM_INDICES)
    return (sx * inv, sy * inv)


def compute_pip_flexion_deg(hand: HandObservation, finger: Finger) -> float:
    """Compute PIP joint flexion in degrees (0 = straight, positive = curled downward)."""
    pts = hand.landmarks_world if hand.landmarks_world else hand.landmarks_image
    mcp_i, pip_i, dip_i, _ = FINGER_JOINT_INDICES[finger]
    mcp = pts[mcp_i]
    pip = pts[pip_i]
    dip = pts[dip_i]

    ux, uy, uz = mcp.x - pip.x, mcp.y - pip.y, mcp.z - pip.z
    vx, vy, vz = dip.x - pip.x, dip.y - pip.y, dip.z - pip.z
    u_len = math.sqrt(ux * ux + uy * uy + uz * uz)
    v_len = math.sqrt(vx * vx + vy * vy + vz * vz)
    if u_len <= 1e-9 or v_len <= 1e-9:
        return 0.0
    cos_angle = (ux * vx + uy * vy + uz * vz) / (u_len * v_len)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    return 180.0 - math.degrees(math.acos(cos_angle))


def _clamp_kbd(value: float) -> float:
    if value < -0.15:
        return -0.15
    if value > 1.15:
        return 1.15
    return value


@dataclass
class HandAnchor:
    """Captured home-row reference frame for a single hand."""

    handedness: Handedness
    palm_center: tuple[float, float]
    palm_scale: float
    neutral_pip_angles: dict[Finger, float] = field(default_factory=dict)
    neutral_tip_offsets: dict[Finger, tuple[float, float]] = field(default_factory=dict)


class HomeRowCalibrator:
    """Captures palm-anchored home-row baselines and adapts slowly during idle holds."""

    def __init__(
        self,
        layout: KeyboardLayout,
        config: AirTouchConfig,
        *,
        mirror_hud: bool = True,
        min_palm_scale: float = 1e-4,
    ) -> None:
        self._layout = layout
        self._config = config
        self._mirror_hud = mirror_hud
        self._min_palm_scale = min_palm_scale
        self._anchors: dict[Handedness, HandAnchor] = {}
        self._calibrated = False
        self._manual_pending = False
        self._hold_start_ms: int | None = None
        self._hold_palms: dict[Handedness, tuple[float, float]] = {}
        self._progress = 0.0
        self._home_targets = self._build_home_targets(layout)
        self._key_pitch_x, self._key_pitch_y = self._compute_key_pitch(layout)

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def progress(self) -> float:
        return self._progress

    def request_calibration(self) -> None:
        """Clear anchors and capture fresh baselines on the next frame with valid hands."""
        self._anchors.clear()
        self._calibrated = False
        self._manual_pending = True
        self._hold_start_ms = None
        self._hold_palms.clear()
        self._progress = 0.0

    def reset(self) -> None:
        """Reset calibration state completely back to uncalibrated."""
        self._anchors.clear()
        self._calibrated = False
        self._manual_pending = False
        self._hold_start_ms = None
        self._hold_palms.clear()
        self._progress = 0.0

    def _capture_anchor(self, hand: HandObservation) -> HandAnchor | None:
        scale = hand.palm_scale()
        if scale < self._min_palm_scale:
            return None
        palm = palm_centroid_hud(hand, mirror_hud=self._mirror_hud)
        angles: dict[Finger, float] = {}
        offsets: dict[Finger, tuple[float, float]] = {}
        for finger in Finger:
            tip = hand.fingertip(finger)
            tip_hud = tip.mirrored_x() if self._mirror_hud else tip
            angles[finger] = compute_pip_flexion_deg(hand, finger)
            offsets[finger] = ((tip_hud.x - palm[0]) / scale, (tip_hud.y - palm[1]) / scale)
        return HandAnchor(
            handedness=hand.handedness,
            palm_center=palm,
            palm_scale=scale,
            neutral_pip_angles=angles,
            neutral_tip_offsets=offsets,
        )

    def _capture_all(self, hands: Sequence[HandObservation]) -> bool:
        captured: dict[Handedness, HandAnchor] = {}
        for hand in hands:
            anchor = self._capture_anchor(hand)
            if anchor is not None:
                captured[hand.handedness] = anchor
        if not captured:
            return False
        self._anchors = captured
        self._calibrated = True
        self._manual_pending = False
        self._hold_start_ms = None
        self._hold_palms.clear()
        self._progress = 1.0
        return True

    def update(self, hands: Sequence[HandObservation], timestamp_ms: int) -> bool:
        """Advance manual or steady-hold auto-calibration. Returns True when calibrated."""
        valid_hands = [h for h in hands if h.palm_scale() >= self._min_palm_scale]
        if self._manual_pending:
            if valid_hands:
                return self._capture_all(valid_hands)
            return False

        if self._calibrated:
            # Capture newly appearing hands seamlessly (e.g., 1-hand start then 2nd hand enters).
            for hand in valid_hands:
                if hand.handedness not in self._anchors:
                    anchor = self._capture_anchor(hand)
                    if anchor is not None:
                        self._anchors[hand.handedness] = anchor
            return True

        if not self._config.auto_calibrate or not valid_hands:
            self._hold_start_ms = None
            self._hold_palms.clear()
            self._progress = 0.0
            return False

        if self._config.calibration_hold_ms == 0:
            return self._capture_all(valid_hands)

        current_palms = {
            h.handedness: palm_centroid_hud(h, mirror_hud=self._mirror_hud) for h in valid_hands
        }
        if self._hold_start_ms is None or not self._hold_palms:
            self._hold_start_ms = timestamp_ms
            self._hold_palms = current_palms
            self._progress = 0.0
            return False

        stable = True
        for handedness, cur in current_palms.items():
            ref = self._hold_palms.get(handedness)
            if ref is None:
                self._hold_palms[handedness] = cur
                continue
            dist = math.hypot(cur[0] - ref[0], cur[1] - ref[1])
            if dist > self._config.idle_stability_threshold:
                stable = False
                break

        if not stable or timestamp_ms < self._hold_start_ms:
            self._hold_start_ms = timestamp_ms
            self._hold_palms = current_palms
            self._progress = 0.0
            return False

        elapsed = timestamp_ms - self._hold_start_ms
        self._progress = min(1.0, max(0.0, elapsed / self._config.calibration_hold_ms))
        if elapsed >= self._config.calibration_hold_ms:
            return self._capture_all(valid_hands)
        return False

    def adapt_idle(self, hands: Sequence[HandObservation], timestamp_ms: int) -> None:
        """Slowly blend palm anchors toward resting posture during idle frames."""
        del timestamp_ms
        if not self._calibrated or self._config.drift_alpha <= 0.0:
            return
        alpha = self._config.drift_alpha
        for hand in hands:
            anchor = self._anchors.get(hand.handedness)
            if anchor is None:
                continue
            scale = hand.palm_scale()
            if scale < self._min_palm_scale:
                continue
            palm = palm_centroid_hud(hand, mirror_hud=self._mirror_hud)
            dist = math.hypot(palm[0] - anchor.palm_center[0], palm[1] - anchor.palm_center[1])
            if dist <= self._config.idle_stability_threshold:
                anchor.palm_center = (
                    (1.0 - alpha) * anchor.palm_center[0] + alpha * palm[0],
                    (1.0 - alpha) * anchor.palm_center[1] + alpha * palm[1],
                )
                anchor.palm_scale = (1.0 - alpha) * anchor.palm_scale + alpha * scale

    def neutral_angle(self, handedness: Handedness, finger: Finger) -> float | None:
        """Return calibrated neutral PIP flexion angle in degrees, if available."""
        anchor = self._anchors.get(handedness)
        if anchor is None:
            return None
        return anchor.neutral_pip_angles.get(finger)

    def project_fingertip(self, hand: HandObservation, finger: Finger) -> tuple[float, float]:
        """Project a fingertip into normalized keyboard coordinates anchored to home row."""
        home_x, home_y = self._home_target(hand.handedness, finger)
        anchor = self._anchors.get(hand.handedness)
        scale = hand.palm_scale()
        if anchor is None or scale < self._min_palm_scale:
            return (home_x, home_y)
        neutral = anchor.neutral_tip_offsets.get(finger)
        if neutral is None:
            return (home_x, home_y)

        palm = palm_centroid_hud(hand, mirror_hud=self._mirror_hud)
        tip = hand.fingertip(finger)
        tip_hud = tip.mirrored_x() if self._mirror_hud else tip
        cur_ox = (tip_hud.x - palm[0]) / scale
        cur_oy = (tip_hud.y - palm[1]) / scale
        dx = cur_ox - neutral[0]
        dy = cur_oy - neutral[1]

        scale_x = self._key_pitch_x / _REACH_PALM_SCALES_PER_KEY
        scale_y = self._key_pitch_y / _REACH_PALM_SCALES_PER_KEY
        return (_clamp_kbd(home_x + dx * scale_x), _clamp_kbd(home_y + dy * scale_y))

    def _home_target(self, handedness: Handedness, finger: Finger) -> tuple[float, float]:
        if (handedness, finger) in self._home_targets:
            return self._home_targets[(handedness, finger)]
        if handedness == Handedness.UNKNOWN:
            return self._home_targets.get((Handedness.LEFT, finger), (0.5, 0.5))
        return (0.5, 0.5)

    @staticmethod
    def _key_center(layout: KeyboardLayout, key_id: str, fallback: tuple[float, float]) -> tuple[
        float, float
    ]:
        spec = layout.key_by_id(key_id)
        return spec.rect.center if spec is not None else fallback

    @classmethod
    def _build_home_targets(
        cls, layout: KeyboardLayout
    ) -> dict[tuple[Handedness, Finger], tuple[float, float]]:
        space = cls._key_center(layout, "SPACE", (0.5, 0.9))
        key_p = layout.key_by_id("P")
        key_l = layout.key_by_id("L")
        right_pinky = (
            (key_p.rect.center_x, key_l.rect.center_y)
            if key_p is not None and key_l is not None
            else (0.88, 0.5)
        )
        return {
            (Handedness.LEFT, Finger.PINKY): cls._key_center(layout, "A", (0.10, 0.5)),
            (Handedness.LEFT, Finger.RING): cls._key_center(layout, "S", (0.19, 0.5)),
            (Handedness.LEFT, Finger.MIDDLE): cls._key_center(layout, "D", (0.28, 0.5)),
            (Handedness.LEFT, Finger.INDEX): cls._key_center(layout, "F", (0.37, 0.5)),
            (Handedness.LEFT, Finger.THUMB): space,
            (Handedness.RIGHT, Finger.THUMB): space,
            (Handedness.RIGHT, Finger.INDEX): cls._key_center(layout, "J", (0.63, 0.5)),
            (Handedness.RIGHT, Finger.MIDDLE): cls._key_center(layout, "K", (0.72, 0.5)),
            (Handedness.RIGHT, Finger.RING): cls._key_center(layout, "L", (0.81, 0.5)),
            (Handedness.RIGHT, Finger.PINKY): right_pinky,
        }

    @staticmethod
    def _compute_key_pitch(layout: KeyboardLayout) -> tuple[float, float]:
        key_d = layout.key_by_id("D")
        key_f = layout.key_by_id("F")
        key_r = layout.key_by_id("R")
        pitch_x = (
            abs(key_f.rect.center_x - key_d.rect.center_x)
            if key_d is not None and key_f is not None
            else 0.091
        )
        pitch_y = (
            abs(key_f.rect.center_y - key_r.rect.center_y)
            if key_f is not None and key_r is not None
            else 0.197
        )
        return (pitch_x or 0.091, pitch_y or 0.197)
