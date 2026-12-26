"""Public contracts, DTOs, events, and protocols for the typing_engine domain."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from virtual_keyboard.hand_tracking.api import Finger, Handedness, HandObservation
from virtual_keyboard.keyboard_layout.api import KeyboardLayout, Rect
from virtual_keyboard.word_decoding.api import DecoderConfig


class TypingEngineError(RuntimeError):
    """Base error raised by typing engine components."""


class TypingModeName(str, Enum):
    """Supported typing interaction modes."""

    AR_OVERLAY = "ar_overlay"
    AIR_TOUCH = "air_touch"


class TriggerMode(str, Enum):
    """Key activation trigger strategies for AR overlay mode."""

    PINCH = "pinch"
    DWELL = "dwell"


class KeyEventAction(str, Enum):
    """Semantic actions emitted by typing engines to output adapters."""

    CHAR = "char"
    SPACE = "space"
    BACKSPACE = "backspace"
    ENTER = "enter"
    SHIFT = "shift"
    CLEAR = "clear"
    MODE_TOGGLE = "mode_toggle"
    REPLACE_WORD = "replace_word"


@dataclass(frozen=True)
class KeyEvent:
    """Domain event representing a resolved key press or word replacement."""

    action: KeyEventAction
    key_id: str
    text: str = ""
    timestamp_ms: int = 0
    handedness: Handedness = Handedness.UNKNOWN
    replace_count: int = 0
    candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.timestamp_ms < 0:
            raise ValueError(f"KeyEvent.timestamp_ms must be >= 0, got {self.timestamp_ms}")
        if self.replace_count < 0:
            raise ValueError(f"KeyEvent.replace_count must be >= 0, got {self.replace_count}")


@dataclass(frozen=True)
class TouchSample:
    """Keyboard-local fingertip strike observation used by Phase 2 word decoding."""

    x: float
    y: float
    finger: Finger
    handedness: Handedness
    timestamp_ms: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.timestamp_ms < 0:
            raise ValueError(f"TouchSample.timestamp_ms must be >= 0, got {self.timestamp_ms}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"TouchSample.confidence must be in [0.0, 1.0], got {self.confidence}")


@dataclass(frozen=True)
class FingerCursorState:
    """Snapshot of a single hand pointer for HUD rendering."""

    handedness: Handedness
    frame_x: float
    frame_y: float
    hovered_key_id: str | None = None
    is_pinching: bool = False
    pinch_ratio: float | None = None
    pinch_progress: float = 0.0
    dwell_progress: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.pinch_progress <= 1.0:
            raise ValueError(
                f"FingerCursorState.pinch_progress must be in [0.0, 1.0], got {self.pinch_progress}"
            )
        if not 0.0 <= self.dwell_progress <= 1.0:
            raise ValueError(
                f"FingerCursorState.dwell_progress must be in [0.0, 1.0], got {self.dwell_progress}"
            )


@dataclass(frozen=True)
class ModeVisualState:
    """Read-only visual state rendered by UI consumers such as ``clients/hud``."""

    mode: TypingModeName
    trigger: TriggerMode
    hud_rect: Rect
    shift_active: bool = False
    cursors: tuple[FingerCursorState, ...] = ()
    hovered_key_ids: tuple[str, ...] = ()
    pressed_key_ids: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    calibrated: bool = True
    status_message: str = ""


@dataclass(frozen=True)
class AirTouchConfig:
    """Typed configuration aligned with ``[air_touch]`` in ``config.example.toml``."""

    calibration_hold_ms: int = 1500
    drift_alpha: float = 0.03
    strike_vel_threshold: float = 0.35
    flexion_delta_deg: float = 12.0
    refractory_ms: int = 180
    auto_calibrate: bool = True
    idle_stability_threshold: float = 0.02
    thumb_space_vel_threshold: float = 0.30
    commit_on_space: bool = True

    def __post_init__(self) -> None:
        if self.calibration_hold_ms < 0:
            raise ValueError(
                f"AirTouchConfig.calibration_hold_ms must be >= 0, got {self.calibration_hold_ms}"
            )
        if not math.isfinite(self.drift_alpha) or not (0.0 <= self.drift_alpha <= 1.0):
            raise ValueError(
                f"AirTouchConfig.drift_alpha must be in [0.0, 1.0], got {self.drift_alpha}"
            )
        if not math.isfinite(self.strike_vel_threshold) or self.strike_vel_threshold <= 0.0:
            raise ValueError(
                f"AirTouchConfig.strike_vel_threshold must be > 0, got {self.strike_vel_threshold}"
            )
        if not math.isfinite(self.flexion_delta_deg) or self.flexion_delta_deg < 0.0:
            raise ValueError(
                f"AirTouchConfig.flexion_delta_deg must be >= 0, got {self.flexion_delta_deg}"
            )
        if self.refractory_ms < 0:
            raise ValueError(
                f"AirTouchConfig.refractory_ms must be >= 0, got {self.refractory_ms}"
            )
        if (
            not math.isfinite(self.idle_stability_threshold)
            or self.idle_stability_threshold <= 0.0
        ):
            raise ValueError(
                "AirTouchConfig.idle_stability_threshold must be > 0, "
                f"got {self.idle_stability_threshold}"
            )
        if (
            not math.isfinite(self.thumb_space_vel_threshold)
            or self.thumb_space_vel_threshold <= 0.0
        ):
            raise ValueError(
                "AirTouchConfig.thumb_space_vel_threshold must be > 0, "
                f"got {self.thumb_space_vel_threshold}"
            )


@dataclass(frozen=True)
class TypingConfig:
    """Typed configuration aligned with ``[typing]`` in ``config.example.toml``."""

    mode: TypingModeName = TypingModeName.AR_OVERLAY
    trigger: TriggerMode = TriggerMode.PINCH
    mirror_hud: bool = True
    hud_rect: Rect | None = None
    pinch_press_ratio: float = 0.28
    pinch_release_ratio: float = 0.38
    pinch_debounce_frames: int = 2
    key_cooldown_ms: int = 220
    dwell_ms: int = 550
    hover_hysteresis_margin: float = 0.012
    press_flash_ms: int = 160
    min_palm_scale: float = 1e-4
    air_touch: AirTouchConfig = AirTouchConfig()
    decoder: DecoderConfig = DecoderConfig()

    def __post_init__(self) -> None:
        if not (0.0 < self.pinch_press_ratio < self.pinch_release_ratio):
            raise ValueError(
                "Expected 0.0 < pinch_press_ratio < pinch_release_ratio, "
                f"got press={self.pinch_press_ratio}, release={self.pinch_release_ratio}"
            )
        if self.pinch_debounce_frames < 1:
            raise ValueError(
                f"pinch_debounce_frames must be >= 1, got {self.pinch_debounce_frames}"
            )
        if self.key_cooldown_ms < 0:
            raise ValueError(f"key_cooldown_ms must be >= 0, got {self.key_cooldown_ms}")
        if self.dwell_ms <= 0:
            raise ValueError(f"dwell_ms must be > 0, got {self.dwell_ms}")
        if self.hover_hysteresis_margin < 0.0:
            raise ValueError(
                f"hover_hysteresis_margin must be >= 0, got {self.hover_hysteresis_margin}"
            )
        if self.press_flash_ms < 0:
            raise ValueError(f"press_flash_ms must be >= 0, got {self.press_flash_ms}")
        if self.min_palm_scale <= 0.0:
            raise ValueError(f"min_palm_scale must be > 0, got {self.min_palm_scale}")


@runtime_checkable
class TypingMode(Protocol):
    """Unified contract implemented by Phase 1 AR overlay and Phase 2 air-touch engines."""

    @property
    def layout(self) -> KeyboardLayout: ...

    def update(self, hands: Sequence[HandObservation], timestamp_ms: int) -> list[KeyEvent]: ...

    def get_visual_state(self) -> ModeVisualState: ...

    def set_trigger(self, trigger: TriggerMode) -> None: ...

    def reset(self) -> None: ...

    def trigger_calibration(self) -> None: ...

    def select_candidate(self, index: int, timestamp_ms: int = 0) -> KeyEvent | None: ...
