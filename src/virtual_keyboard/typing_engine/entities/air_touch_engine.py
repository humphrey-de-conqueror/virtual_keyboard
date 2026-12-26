"""Phase 2 10-finger palm-anchored air-touch engine integrated with word_decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence

from virtual_keyboard.hand_tracking.api import Finger, Handedness, HandObservation
from virtual_keyboard.keyboard_layout.api import (
    KeyAction,
    KeyboardLayout,
    KeySpec,
    Rect,
    get_qwerty_layout,
    hit_test,
    project_to_frame,
)
from virtual_keyboard.typing_engine.api.contracts import (
    FingerCursorState,
    KeyEvent,
    KeyEventAction,
    ModeVisualState,
    TouchSample,
    TriggerMode,
    TypingConfig,
    TypingModeName,
)
from virtual_keyboard.typing_engine.entities.calibration import HomeRowCalibrator
from virtual_keyboard.typing_engine.entities.strike_detector import TenFingerStrikeDetector
from virtual_keyboard.word_decoding.api import (
    TapObservation,
    WordDecoder,
    create_word_decoder,
)

_NON_THUMB_FINGERS = (Finger.INDEX, Finger.MIDDLE, Finger.RING, Finger.PINKY)


class AirTouchEngine:
    """10-finger home-row air typing engine with probabilistic word decoding."""

    def __init__(
        self,
        config: TypingConfig | None = None,
        *,
        layout: KeyboardLayout | None = None,
        decoder: WordDecoder | None = None,
    ) -> None:
        self._config = config or TypingConfig(mode=TypingModeName.AIR_TOUCH)
        self._layout = layout or get_qwerty_layout()
        self._hud_rect: Rect = self._config.hud_rect or self._layout.default_hud_rect
        self._trigger = self._config.trigger
        self._decoder: WordDecoder = decoder or create_word_decoder(
            self._config.decoder, layout=self._layout
        )
        self._calibrator = HomeRowCalibrator(
            self._layout,
            self._config.air_touch,
            mirror_hud=self._config.mirror_hud,
            min_palm_scale=self._config.min_palm_scale,
        )
        self._detector = TenFingerStrikeDetector(
            self._config.air_touch,
            mirror_hud=self._config.mirror_hud,
            min_palm_scale=self._config.min_palm_scale,
        )
        self._shift_active = False
        self._active_samples: list[TouchSample] = []
        self._active_raw_chars: list[str] = []
        self._candidates: tuple[str, ...] = ()
        self._last_committed_word = ""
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

        calibrated = self._calibrator.update(hands, ts_ms)
        if not calibrated:
            cursors: list[FingerCursorState] = []
            for hand in hands:
                tip = hand.fingertip(Finger.INDEX)
                hud_pt = tip.mirrored_x() if self._config.mirror_hud else tip
                cursors.append(
                    FingerCursorState(
                        handedness=hand.handedness,
                        frame_x=hud_pt.x,
                        frame_y=hud_pt.y,
                    )
                )
            self._last_cursors = tuple(cursors)
            self._last_hovered_ids = ()
            self._prune_flashes(ts_ms)
            return []

        strikes = self._detector.detect(hands, ts_ms, self._calibrator.neutral_angle)
        if not strikes:
            self._calibrator.adapt_idle(hands, ts_ms)

        cursors = []
        hovered_ids: list[str] = []
        hands_by_label: dict[Handedness, HandObservation] = {}
        for hand in hands:
            hands_by_label.setdefault(hand.handedness, hand)
            for finger in _NON_THUMB_FINGERS:
                kbd_x, kbd_y = self._calibrator.project_fingertip(hand, finger)
                hit = hit_test(
                    self._layout,
                    kbd_x,
                    kbd_y,
                    hysteresis_margin=self._config.hover_hysteresis_margin,
                )
                key_id = hit.key.key_id if hit is not None else None
                if key_id is not None and key_id not in hovered_ids:
                    hovered_ids.append(key_id)
                fx, fy = project_to_frame(kbd_x, kbd_y, self._hud_rect)
                cursors.append(
                    FingerCursorState(
                        handedness=hand.handedness,
                        frame_x=fx,
                        frame_y=fy,
                        hovered_key_id=key_id,
                    )
                )

        events: list[KeyEvent] = []
        for strike in strikes:
            if strike.finger == Finger.THUMB:
                events.append(self._handle_space(strike.handedness, ts_ms))
                continue

            hand = hands_by_label.get(strike.handedness)
            if hand is None:
                continue
            kbd_x, kbd_y = self._calibrator.project_fingertip(hand, strike.finger)
            ev = self._handle_finger_strike(
                kbd_x, kbd_y, strike.handedness, strike.finger, strike.confidence, ts_ms
            )
            if ev is not None:
                events.append(ev)

        self._last_cursors = tuple(cursors)
        self._last_hovered_ids = tuple(hovered_ids)
        self._prune_flashes(ts_ms)
        return events

    def select_candidate(self, index: int, timestamp_ms: int = 0) -> KeyEvent | None:
        if index < 0 or index >= len(self._candidates):
            return None
        ts_ms = max(0, int(timestamp_ms))
        chosen = self._candidates[index]

        if self._active_raw_chars:
            formatted = self._apply_leading_case(chosen, self._active_raw_chars[0])
            replace_count = len(self._active_raw_chars)
            self._last_committed_word = formatted
            self._active_samples.clear()
            self._active_raw_chars.clear()
            return KeyEvent(
                action=KeyEventAction.REPLACE_WORD,
                key_id="CANDIDATE",
                text=f"{formatted} ",
                timestamp_ms=ts_ms,
                replace_count=replace_count,
                candidates=self._candidates,
            )

        if self._last_committed_word:
            formatted = self._apply_leading_case(chosen, self._last_committed_word[0])
            replace_count = len(self._last_committed_word) + 1
            self._last_committed_word = formatted
            return KeyEvent(
                action=KeyEventAction.REPLACE_WORD,
                key_id="CANDIDATE",
                text=f"{formatted} ",
                timestamp_ms=ts_ms,
                replace_count=replace_count,
                candidates=self._candidates,
            )
        return None

    def get_visual_state(self) -> ModeVisualState:
        flash_ms = self._config.press_flash_ms
        pressed = tuple(
            key_id
            for key_id, press_ts in self._recent_press_ms.items()
            if 0 <= (self._last_timestamp_ms - press_ts) <= flash_ms
        )
        if self._calibrator.calibrated:
            status = "Air Touch ready"
        else:
            pct = int(round(self._calibrator.progress * 100.0))
            status = f"Hold hands steady or press [C] to calibrate ({pct}%)"
        return ModeVisualState(
            mode=TypingModeName.AIR_TOUCH,
            trigger=self._trigger,
            hud_rect=self._hud_rect,
            shift_active=self._shift_active,
            cursors=self._last_cursors,
            hovered_key_ids=self._last_hovered_ids,
            pressed_key_ids=pressed,
            candidates=self._candidates,
            calibrated=self._calibrator.calibrated,
            status_message=status,
        )

    def set_trigger(self, trigger: TriggerMode) -> None:
        self._trigger = trigger

    def trigger_calibration(self) -> None:
        self._calibrator.request_calibration()
        self._detector.reset()
        self._active_samples.clear()
        self._active_raw_chars.clear()
        self._candidates = ()
        self._last_committed_word = ""

    def reset(self) -> None:
        self._calibrator.reset()
        self._detector.reset()
        self._shift_active = False
        self._active_samples.clear()
        self._active_raw_chars.clear()
        self._candidates = ()
        self._last_committed_word = ""
        self._recent_press_ms.clear()
        self._last_timestamp_ms = 0
        self._last_cursors = ()
        self._last_hovered_ids = ()

    def _handle_space(self, handedness: Handedness, timestamp_ms: int) -> KeyEvent:
        self._recent_press_ms["SPACE"] = timestamp_ms
        if self._active_samples and self._config.air_touch.commit_on_space:
            obs = self._to_observations(self._active_samples)
            decoded = self._decoder.decode(obs, partial=False)
            cand_words = tuple(c.word for c in decoded[:3])
            raw_word = "".join(self._active_raw_chars)
            best = cand_words[0] if cand_words else raw_word
            formatted = self._apply_leading_case(best, self._active_raw_chars[0])
            replace_count = len(self._active_raw_chars)
            self._candidates = cand_words
            self._last_committed_word = formatted
            self._active_samples.clear()
            self._active_raw_chars.clear()
            return KeyEvent(
                action=KeyEventAction.REPLACE_WORD,
                key_id="SPACE",
                text=f"{formatted} ",
                timestamp_ms=timestamp_ms,
                handedness=handedness,
                replace_count=replace_count,
                candidates=cand_words,
            )

        self._candidates = ()
        self._last_committed_word = ""
        return KeyEvent(
            action=KeyEventAction.SPACE,
            key_id="SPACE",
            text=" ",
            timestamp_ms=timestamp_ms,
            handedness=handedness,
        )

    def _handle_finger_strike(
        self,
        kbd_x: float,
        kbd_y: float,
        handedness: Handedness,
        finger: Finger,
        confidence: float,
        timestamp_ms: int,
    ) -> KeyEvent | None:
        self._last_committed_word = ""
        hit = hit_test(self._layout, kbd_x, kbd_y, hysteresis_margin=0.0)
        if hit is not None:
            action = hit.key.action
            if action == KeyAction.BACKSPACE:
                self._recent_press_ms[hit.key.key_id] = timestamp_ms
                if self._active_samples:
                    self._active_samples.pop()
                    self._active_raw_chars.pop()
                    self._refresh_candidates()
                return KeyEvent(
                    action=KeyEventAction.BACKSPACE,
                    key_id=hit.key.key_id,
                    timestamp_ms=timestamp_ms,
                    handedness=handedness,
                    candidates=self._candidates,
                )
            if action == KeyAction.ENTER:
                self._recent_press_ms[hit.key.key_id] = timestamp_ms
                if self._active_samples and self._config.air_touch.commit_on_space:
                    obs = self._to_observations(self._active_samples)
                    decoded = self._decoder.decode(obs, partial=False)
                    cand_words = tuple(c.word for c in decoded[:3])
                    raw_word = "".join(self._active_raw_chars)
                    best = cand_words[0] if cand_words else raw_word
                    formatted = self._apply_leading_case(best, self._active_raw_chars[0])
                    replace_count = len(self._active_raw_chars)
                    self._candidates = cand_words
                    self._last_committed_word = ""
                    self._active_samples.clear()
                    self._active_raw_chars.clear()
                    return KeyEvent(
                        action=KeyEventAction.REPLACE_WORD,
                        key_id=hit.key.key_id,
                        text=f"{formatted}\n",
                        timestamp_ms=timestamp_ms,
                        handedness=handedness,
                        replace_count=replace_count,
                        candidates=cand_words,
                    )
                self._candidates = ()
                return KeyEvent(
                    action=KeyEventAction.ENTER,
                    key_id=hit.key.key_id,
                    text="\n",
                    timestamp_ms=timestamp_ms,
                    handedness=handedness,
                )
            if action == KeyAction.SHIFT:
                self._recent_press_ms[hit.key.key_id] = timestamp_ms
                self._shift_active = not self._shift_active
                return KeyEvent(
                    action=KeyEventAction.SHIFT,
                    key_id=hit.key.key_id,
                    timestamp_ms=timestamp_ms,
                    handedness=handedness,
                )

        nearest = self._nearest_alpha_key(kbd_x, kbd_y)
        if nearest is None:
            return None

        ch = nearest.shift_char if self._shift_active else nearest.char
        self._shift_active = False
        self._recent_press_ms[nearest.key_id] = timestamp_ms
        self._active_samples.append(
            TouchSample(
                x=kbd_x,
                y=kbd_y,
                finger=finger,
                handedness=handedness,
                timestamp_ms=timestamp_ms,
                confidence=confidence,
            )
        )
        self._active_raw_chars.append(ch)
        self._refresh_candidates()
        return KeyEvent(
            action=KeyEventAction.CHAR,
            key_id=nearest.key_id,
            text=ch,
            timestamp_ms=timestamp_ms,
            handedness=handedness,
            candidates=self._candidates,
        )

    def _nearest_alpha_key(self, kbd_x: float, kbd_y: float) -> KeySpec | None:
        alpha = self._layout.alpha_keys()
        if not alpha:
            return None
        sx = self._decoder.config.sigma_x
        sy = self._decoder.config.sigma_y
        return min(
            alpha,
            key=lambda spec: math.hypot(
                (kbd_x - spec.rect.center_x) / sx,
                (kbd_y - spec.rect.center_y) / sy,
            ),
        )

    def _refresh_candidates(self) -> None:
        if not self._active_samples:
            self._candidates = ()
            return
        obs = self._to_observations(self._active_samples)
        decoded = self._decoder.decode(obs, partial=True)
        self._candidates = tuple(c.word for c in decoded[:3])

    @staticmethod
    def _to_observations(samples: Sequence[TouchSample]) -> list[TapObservation]:
        return [
            TapObservation(
                x=s.x,
                y=s.y,
                hand=s.handedness.value,  # type: ignore[arg-type]
                finger=s.finger.value,  # type: ignore[arg-type]
                confidence=s.confidence,
            )
            for s in samples
        ]

    @staticmethod
    def _apply_leading_case(word: str, first_raw_char: str) -> str:
        if first_raw_char.isupper() and word:
            return word[0].upper() + word[1:]
        return word

    def _prune_flashes(self, timestamp_ms: int) -> None:
        flash_ms = self._config.press_flash_ms
        expired = [
            key_id
            for key_id, press_ts in self._recent_press_ms.items()
            if timestamp_ms < press_ts or (timestamp_ms - press_ts) > flash_ms
        ]
        for key_id in expired:
            del self._recent_press_ms[key_id]
