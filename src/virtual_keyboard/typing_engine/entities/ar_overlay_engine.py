"""Phase 1 AR overlay typing engine with scale-invariant pinch and dwell triggers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from virtual_keyboard.hand_tracking.api import Finger, Handedness, HandObservation
from virtual_keyboard.keyboard_layout.api import (
    KeyAction,
    KeyboardLayout,
    KeySpec,
    Rect,
    get_qwerty_layout,
    hit_test,
    project_to_keyboard,
)
from virtual_keyboard.typing_engine.api.contracts import (
    FingerCursorState,
    KeyEvent,
    KeyEventAction,
    ModeVisualState,
    TriggerMode,
    TypingConfig,
    TypingModeName,
)

HandKey = tuple[Handedness, int]

_ACTION_MAP: dict[KeyAction, KeyEventAction] = {
    KeyAction.CHAR: KeyEventAction.CHAR,
    KeyAction.SPACE: KeyEventAction.SPACE,
    KeyAction.BACKSPACE: KeyEventAction.BACKSPACE,
    KeyAction.ENTER: KeyEventAction.ENTER,
    KeyAction.SHIFT: KeyEventAction.SHIFT,
    KeyAction.CLEAR: KeyEventAction.CLEAR,
    KeyAction.MODE_TOGGLE: KeyEventAction.MODE_TOGGLE,
}


@dataclass
class _HandPointerState:
    hovered_key_id: str | None = None
    is_pinching: bool = False
    pinch_below_frames: int = 0
    dwell_key_id: str | None = None
    dwell_start_ms: int | None = None
    dwell_fired: bool = False

    def reset_triggers(self) -> None:
        self.is_pinching = False
        self.pinch_below_frames = 0
        self.dwell_key_id = None
        self.dwell_start_ms = None
        self.dwell_fired = False


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


class AROverlayEngine:
    """Two-hand mirrored AR overlay keyboard engine supporting pinch and dwell activation."""

    def __init__(
        self,
        config: TypingConfig | None = None,
        *,
        layout: KeyboardLayout | None = None,
    ) -> None:
        self._config = config or TypingConfig()
        self._layout = layout or get_qwerty_layout()
        self._hud_rect: Rect = self._config.hud_rect or self._layout.default_hud_rect
        self._trigger: TriggerMode = self._config.trigger
        self._shift_active = False
        self._pointer_states: dict[HandKey, _HandPointerState] = {}
        self._last_key_press_ms: dict[str, int] = {}
        self._recent_press_ms: dict[str, int] = {}
        self._last_timestamp_ms = 0
        self._last_cursors: tuple[FingerCursorState, ...] = ()
        self._last_hovered_ids: tuple[str, ...] = ()

    @property
    def layout(self) -> KeyboardLayout:
        return self._layout

    def update(self, hands: Sequence[HandObservation], timestamp_ms: int) -> list[KeyEvent]:
        ts_ms = max(0, int(timestamp_ms))
        self._last_timestamp_ms = ts_ms

        counts: dict[Handedness, int] = {}
        active_keys: set[HandKey] = set()
        events: list[KeyEvent] = []
        cursors: list[FingerCursorState] = []
        hovered_ids: list[str] = []

        for hand in hands:
            occ = counts.get(hand.handedness, 0)
            counts[hand.handedness] = occ + 1
            hand_key: HandKey = (hand.handedness, occ)
            active_keys.add(hand_key)

            state = self._pointer_states.get(hand_key)
            if state is None:
                state = _HandPointerState()
                self._pointer_states[hand_key] = state

            raw_index = hand.fingertip(Finger.INDEX)
            hud_point = raw_index.mirrored_x() if self._config.mirror_hud else raw_index
            kbd_x, kbd_y = project_to_keyboard(hud_point.x, hud_point.y, self._hud_rect)

            hit = hit_test(
                self._layout,
                kbd_x,
                kbd_y,
                previous_key_id=state.hovered_key_id,
                hysteresis_margin=self._config.hover_hysteresis_margin,
            )
            hovered_key = hit.key if hit is not None else None
            state.hovered_key_id = hovered_key.key_id if hovered_key is not None else None
            if hovered_key is not None and hovered_key.key_id not in hovered_ids:
                hovered_ids.append(hovered_key.key_id)

            pinch_ratio = self._compute_pinch_ratio(hand)
            pinch_progress = self._compute_pinch_progress(pinch_ratio)
            dwell_progress = 0.0

            if self._trigger == TriggerMode.PINCH:
                event = self._update_pinch(state, hand.handedness, hovered_key, pinch_ratio, ts_ms)
                if event is not None:
                    events.append(event)
            else:
                event, dwell_progress = self._update_dwell(
                    state, hand.handedness, hovered_key, ts_ms
                )
                if event is not None:
                    events.append(event)

            cursors.append(
                FingerCursorState(
                    handedness=hand.handedness,
                    frame_x=hud_point.x,
                    frame_y=hud_point.y,
                    hovered_key_id=state.hovered_key_id,
                    is_pinching=state.is_pinching,
                    pinch_ratio=pinch_ratio,
                    pinch_progress=pinch_progress,
                    dwell_progress=dwell_progress,
                )
            )

        # Drop state for hands that left the frame so re-entry starts fresh.
        stale_keys = [key for key in self._pointer_states if key not in active_keys]
        for key in stale_keys:
            del self._pointer_states[key]

        # Prune expired press flash entries.
        flash_ms = self._config.press_flash_ms
        expired = [
            key_id
            for key_id, press_ts in self._recent_press_ms.items()
            if ts_ms < press_ts or (ts_ms - press_ts) > flash_ms
        ]
        for key_id in expired:
            del self._recent_press_ms[key_id]

        self._last_cursors = tuple(cursors)
        self._last_hovered_ids = tuple(hovered_ids)
        return events

    def get_visual_state(self) -> ModeVisualState:
        flash_ms = self._config.press_flash_ms
        pressed = tuple(
            key_id
            for key_id, press_ts in self._recent_press_ms.items()
            if 0 <= (self._last_timestamp_ms - press_ts) <= flash_ms
        )
        return ModeVisualState(
            mode=TypingModeName.AR_OVERLAY,
            trigger=self._trigger,
            hud_rect=self._hud_rect,
            shift_active=self._shift_active,
            cursors=self._last_cursors,
            hovered_key_ids=self._last_hovered_ids,
            pressed_key_ids=pressed,
            candidates=(),
            calibrated=True,
            status_message=f"AR Overlay ({self._trigger.value})",
        )

    def set_trigger(self, trigger: TriggerMode) -> None:
        if trigger == self._trigger:
            return
        self._trigger = trigger
        for state in self._pointer_states.values():
            state.reset_triggers()

    def reset(self) -> None:
        self._shift_active = False
        self._pointer_states.clear()
        self._last_key_press_ms.clear()
        self._recent_press_ms.clear()
        self._last_timestamp_ms = 0
        self._last_cursors = ()
        self._last_hovered_ids = ()

    def trigger_calibration(self) -> None:
        """AR overlay uses fixed HUD projection and requires no calibration."""

    def select_candidate(self, index: int, timestamp_ms: int = 0) -> KeyEvent | None:
        """AR overlay does not emit word-decoder candidate suggestions."""
        del index, timestamp_ms
        return None

    def _compute_pinch_ratio(self, hand: HandObservation) -> float | None:
        palm = hand.palm_scale()
        if palm < self._config.min_palm_scale:
            return None
        thumb_tip = hand.fingertip(Finger.THUMB)
        index_tip = hand.fingertip(Finger.INDEX)
        return thumb_tip.distance_2d(index_tip) / palm

    def _compute_pinch_progress(self, pinch_ratio: float | None) -> float:
        if pinch_ratio is None:
            return 0.0
        far = self._config.pinch_release_ratio * 1.5
        near = self._config.pinch_press_ratio
        if far <= near:
            return 1.0 if pinch_ratio <= near else 0.0
        return _clamp01((far - pinch_ratio) / (far - near))

    def _update_pinch(
        self,
        state: _HandPointerState,
        handedness: Handedness,
        hovered_key: KeySpec | None,
        pinch_ratio: float | None,
        timestamp_ms: int,
    ) -> KeyEvent | None:
        if not state.is_pinching:
            if pinch_ratio is not None and pinch_ratio <= self._config.pinch_press_ratio:
                state.pinch_below_frames += 1
                if state.pinch_below_frames >= self._config.pinch_debounce_frames:
                    # Latch even if not hovering a key to prevent slide-in triggers.
                    state.is_pinching = True
                    if hovered_key is not None:
                        return self._maybe_emit_key(hovered_key, handedness, timestamp_ms)
            else:
                state.pinch_below_frames = 0
            return None

        if pinch_ratio is None or pinch_ratio >= self._config.pinch_release_ratio:
            state.is_pinching = False
            state.pinch_below_frames = 0
        return None

    def _update_dwell(
        self,
        state: _HandPointerState,
        handedness: Handedness,
        hovered_key: KeySpec | None,
        timestamp_ms: int,
    ) -> tuple[KeyEvent | None, float]:
        if hovered_key is None:
            state.dwell_key_id = None
            state.dwell_start_ms = None
            state.dwell_fired = False
            return None, 0.0

        if state.dwell_key_id != hovered_key.key_id or state.dwell_start_ms is None:
            state.dwell_key_id = hovered_key.key_id
            state.dwell_start_ms = timestamp_ms
            state.dwell_fired = False
            return None, 0.0

        elapsed = max(0, timestamp_ms - state.dwell_start_ms)
        progress = _clamp01(elapsed / self._config.dwell_ms)
        if elapsed >= self._config.dwell_ms and not state.dwell_fired:
            state.dwell_fired = True
            event = self._maybe_emit_key(hovered_key, handedness, timestamp_ms)
            return event, 1.0
        return None, progress

    def _maybe_emit_key(
        self,
        key: KeySpec,
        handedness: Handedness,
        timestamp_ms: int,
    ) -> KeyEvent | None:
        last_press = self._last_key_press_ms.get(key.key_id)
        if last_press is not None and 0 <= (timestamp_ms - last_press) < (
            self._config.key_cooldown_ms
        ):
            return None

        self._last_key_press_ms[key.key_id] = timestamp_ms
        self._recent_press_ms[key.key_id] = timestamp_ms

        event_action = _ACTION_MAP[key.action]
        if key.action == KeyAction.SHIFT:
            self._shift_active = not self._shift_active
            return KeyEvent(
                action=event_action,
                key_id=key.key_id,
                text="",
                timestamp_ms=timestamp_ms,
                handedness=handedness,
            )

        if key.action == KeyAction.CHAR:
            text = key.shift_char if self._shift_active else key.char
            self._shift_active = False
            return KeyEvent(
                action=event_action,
                key_id=key.key_id,
                text=text,
                timestamp_ms=timestamp_ms,
                handedness=handedness,
            )

        return KeyEvent(
            action=event_action,
            key_id=key.key_id,
            text=key.char,
            timestamp_ms=timestamp_ms,
            handedness=handedness,
        )
