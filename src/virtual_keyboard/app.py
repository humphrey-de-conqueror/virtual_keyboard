"""Application orchestration loop wiring domain APIs to the HUD consumer."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from virtual_keyboard.config import AppConfig, repo_root
from virtual_keyboard.hand_tracking.api import (
    INDEX_TIP,
    LANDMARK_COUNT,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
    FilterConfig,
    Handedness,
    HandObservation,
    HandSmootherProtocol,
    HandTracker,
    Point3D,
    create_hand_smoother,
    create_hand_tracker,
)
from virtual_keyboard.key_output.api import (
    BufferSnapshot,
    OSInputUnavailableError,
    OutputBackend,
    OutputConfig,
    OutputMode,
    create_output_backend,
)
from virtual_keyboard.keyboard_layout.api import (
    KeyboardLayout,
    get_qwerty_layout,
    project_to_frame,
)
from virtual_keyboard.sensing.api import SensorBackend, SensorConfig, create_sensor
from virtual_keyboard.typing_engine.api import (
    KeyEvent,
    TriggerMode,
    TypingConfig,
    TypingEngineError,
    TypingMode,
    TypingModeName,
    create_typing_engine,
)


def _ensure_clients_importable() -> None:
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def load_hud_renderer(*, prefer_opencv: bool = True) -> Any:
    """Import and construct ``clients.hud.renderer.HudRenderer`` dynamically."""
    _ensure_clients_importable()
    from clients.hud import HudRenderer

    return HudRenderer(prefer_opencv=prefer_opencv)


def load_hud_helpers() -> tuple[Any, Callable[[str | Path, np.ndarray], Path]]:
    """Return ``(HudRenderState, write_png)`` from ``clients.hud``."""
    _ensure_clients_importable()
    from clients.hud import HudRenderState, write_png

    return HudRenderState, write_png


@dataclass(frozen=True)
class StepResult:
    """Single-frame pipeline output returned by ``VirtualKeyboardApp.step()``."""

    frame_index: int
    timestamp_ms: int
    events: tuple[KeyEvent, ...]
    visual: Any
    buffer: BufferSnapshot
    hands: tuple[HandObservation, ...]
    fps: float
    rgb_frame: np.ndarray


class VirtualKeyboardApp:
    """Coordinates sensing -> tracking -> smoothing -> typing_engine -> key_output -> HUD."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        sensor: SensorBackend | None = None,
        tracker: HandTracker | None = None,
        smoother: HandSmootherProtocol | None = None,
        typing_engine: TypingMode | None = None,
        output_backend: OutputBackend | None = None,
        hud_renderer: Any | None = None,
    ) -> None:
        self._config = config or AppConfig()
        self._sensor = sensor or create_sensor(self._config.sensor)
        self._tracker = tracker or create_hand_tracker(self._config.tracking)
        self._smoother = smoother or create_hand_smoother(self._config.filter)
        self._typing_engine = typing_engine or create_typing_engine(self._config.typing)
        self._output = output_backend or create_output_backend(self._config.output)
        self._hud_renderer = hud_renderer
        self._notice = ""
        self._last_perf_s: float | None = None
        self._last_timestamp_ms: int = 0
        self._fps = 0.0

    @property
    def notice(self) -> str:
        return self._notice

    @property
    def output_backend(self) -> OutputBackend:
        return self._output

    @property
    def typing_engine(self) -> TypingMode:
        return self._typing_engine

    def _emit_event(self, event: KeyEvent) -> None:
        try:
            self._output.emit(event)
        except OSInputUnavailableError as exc:
            # Fail safe to preview mode instead of crashing mid-session.
            prev_text = self._output.snapshot().text
            self._output.close()
            self._output = create_output_backend(
                OutputConfig(mode=OutputMode.PREVIEW),
                initial_text=prev_text,
            )
            self._notice = f"Reverted to preview: {exc}"
            self._output.emit(event)

    def step(self) -> StepResult | None:
        frame = self._sensor.read()
        if frame is None:
            return None

        now_s = time.perf_counter()
        if self._last_perf_s is not None and now_s > self._last_perf_s:
            inst_fps = 1.0 / (now_s - self._last_perf_s)
            self._fps = inst_fps if self._fps == 0.0 else (0.85 * self._fps + 0.15 * inst_fps)
        self._last_perf_s = now_s
        self._last_timestamp_ms = frame.timestamp_ms

        raw_hands = self._tracker.process(frame)
        hands = self._smoother.smooth(raw_hands, frame.timestamp_ms)
        events = self._typing_engine.update(hands, frame.timestamp_ms)

        for event in events:
            self._emit_event(event)

        visual = self._typing_engine.get_visual_state()
        snap = self._output.snapshot()
        rgb = frame.rgb
        if rgb is None:
            rgb = np.zeros((frame.height, frame.width, 3), dtype=np.uint8)

        return StepResult(
            frame_index=frame.frame_index,
            timestamp_ms=frame.timestamp_ms,
            events=tuple(events),
            visual=visual,
            buffer=snap,
            hands=tuple(hands),
            fps=self._fps,
            rgb_frame=rgb,
        )

    def handle_hotkey(self, key_code: int) -> bool:
        """Process a single keyboard hotkey. Returns ``False`` when the user requests exit."""
        if key_code in (27, ord("q"), ord("Q")):
            return False

        if key_code in (ord("1"), ord("2"), ord("3")):
            cand_idx = key_code - ord("1")
            event = self._typing_engine.select_candidate(cand_idx, self._last_timestamp_ms)
            if event is not None:
                self._emit_event(event)
                self._notice = f"Candidate: {event.text.strip()}"
            return True

        if key_code in (ord("t"), ord("T")):
            cur = self._typing_engine.get_visual_state().trigger
            nxt = TriggerMode.DWELL if cur == TriggerMode.PINCH else TriggerMode.PINCH
            self._typing_engine.set_trigger(nxt)
            self._notice = f"Trigger: {nxt.value}"
            return True

        if key_code in (ord("p"), ord("P")):
            paused = not self._output.paused
            self._output.set_paused(paused)
            self._notice = "Output paused" if paused else "Output resumed"
            return True

        if key_code in (ord("i"), ord("I")):
            cur_snap = self._output.snapshot()
            target_mode = OutputMode.PREVIEW if cur_snap.mode == OutputMode.OS else OutputMode.OS
            try:
                next_out = create_output_backend(
                    OutputConfig(mode=target_mode, paused=cur_snap.paused),
                    initial_text=cur_snap.text,
                )
            except OSInputUnavailableError as exc:
                self._notice = f"OS input unavailable: {exc}"
                return True
            self._output.close()
            self._output = next_out
            self._notice = (
                "LIVE OS INPUT enabled" if target_mode == OutputMode.OS else "Preview-only mode"
            )
            return True

        if key_code in (ord("c"), ord("C")):
            self._typing_engine.trigger_calibration()
            self._notice = "Calibration requested"
            return True

        if key_code in (ord("m"), ord("M")):
            cur_mode = self._typing_engine.get_visual_state().mode
            target_mode_name = (
                TypingModeName.AIR_TOUCH
                if cur_mode == TypingModeName.AR_OVERLAY
                else TypingModeName.AR_OVERLAY
            )
            try:
                next_cfg = replace(
                    self._config.typing,
                    mode=target_mode_name,
                    mirror_hud=self._config.sensor.mirror_hud,
                    decoder=self._config.decoder,
                )
                next_engine = create_typing_engine(
                    next_cfg,
                    layout=self._typing_engine.layout,
                )
            except TypingEngineError:
                self._notice = f"Mode '{target_mode_name.value}' not available yet"
                return True
            self._typing_engine = next_engine
            self._notice = f"Mode: {target_mode_name.value}"
            return True

        return True

    def run(
        self,
        *,
        max_frames: int | None = None,
        headless: bool = False,
        window_title: str = "Virtual Keyboard (Preview Default)",
    ) -> BufferSnapshot:
        """Run the main capture/track/type loop until EOF, hotkey exit, or ``max_frames``."""
        cv2_mod: Any | None = None
        renderer = self._hud_renderer
        render_state_cls: Any | None = None
        if not headless:
            import cv2 as cv2_real

            cv2_mod = cv2_real
            renderer = renderer or load_hud_renderer(prefer_opencv=True)
            render_state_cls, _ = load_hud_helpers()

        processed = 0
        try:
            self._sensor.open()
            while max_frames is None or processed < max_frames:
                result = self.step()
                if result is None:
                    break
                processed += 1

                if not headless and cv2_mod is not None and renderer is not None:
                    assert render_state_cls is not None
                    hud_state = render_state_cls(
                        visual=result.visual,
                        layout=self._typing_engine.layout,
                        buffer=result.buffer,
                        hands=result.hands,
                        fps=result.fps,
                        mirror_hud=self._config.sensor.mirror_hud,
                        notice=self._notice,
                    )
                    rgb_out = renderer.render(result.rgb_frame, hud_state)
                    bgr_out = cv2_mod.cvtColor(rgb_out, cv2_mod.COLOR_RGB2BGR)
                    cv2_mod.imshow(window_title, bgr_out)
                    key = cv2_mod.waitKey(1) & 0xFF
                    if key != 255 and not self.handle_hotkey(key):
                        break
        finally:
            self._sensor.close()
            self._tracker.close()
            self._output.close()
            if cv2_mod is not None:
                cv2_mod.destroyAllWindows()

        return self._output.snapshot()


def _make_demo_hand(
    layout: KeyboardLayout,
    handedness: Handedness,
    key_id: str,
    timestamp_ms: int,
    *,
    pinch_ratio: float,
) -> HandObservation:
    key = layout.key_by_id(key_id)
    assert key is not None, f"Missing demo key '{key_id}'"
    hud_x, hud_y = project_to_frame(key.rect.center_x, key.rect.center_y, layout.default_hud_rect)
    raw_x = 1.0 - hud_x
    raw_y = hud_y
    palm_scale = 0.16

    pts = [Point3D(raw_x, raw_y + palm_scale * 0.45, 0.0) for _ in range(LANDMARK_COUNT)]
    pts[WRIST] = Point3D(raw_x, raw_y + palm_scale, 0.0)
    pts[MIDDLE_MCP] = Point3D(raw_x, raw_y, 0.0)
    pts[INDEX_TIP] = Point3D(raw_x, raw_y, 0.0)
    pts[THUMB_TIP] = Point3D(raw_x + pinch_ratio * palm_scale, raw_y, 0.0)
    # Give fingers recognizable spread for skeleton rendering.
    spread = (-0.045, -0.02, 0.01, 0.04)
    for finger_idx, dx in enumerate(spread):
        base = 5 + finger_idx * 4
        if base != MIDDLE_MCP:
            pts[base] = Point3D(raw_x + dx * 0.6, raw_y + palm_scale * 0.45, 0.0)
        pts[base + 1] = Point3D(raw_x + dx * 0.8, raw_y + palm_scale * 0.25, 0.0)
        pts[base + 2] = Point3D(raw_x + dx * 0.9, raw_y + palm_scale * 0.10, 0.0)
        if base + 3 != INDEX_TIP:
            pts[base + 3] = Point3D(raw_x + dx, raw_y, 0.0)
    pts[1] = Point3D(raw_x - 0.025, raw_y + palm_scale * 0.72, 0.0)
    pts[2] = Point3D(raw_x - 0.01, raw_y + palm_scale * 0.48, 0.0)
    pts[3] = Point3D(raw_x + 0.01, raw_y + palm_scale * 0.22, 0.0)

    return HandObservation(
        handedness=handedness,
        landmarks_image=tuple(pts),
        confidence=0.97,
        timestamp_ms=timestamp_ms,
    )


def render_demo_frame(
    output_path: str | Path = "demo_hud.png",
    *,
    width: int = 1280,
    height: int = 720,
    trigger: TriggerMode = TriggerMode.PINCH,
) -> dict[str, Any]:
    """Render a deterministic Phase 1 HUD preview PNG using real domain APIs (no webcam)."""
    layout = get_qwerty_layout()
    sensor = create_sensor(
        SensorConfig(backend="synthetic", width=width, height=height, max_frames=6)
    )
    smoother = create_hand_smoother(FilterConfig(enabled=False))
    engine = create_typing_engine(
        TypingConfig(
            mode=TypingModeName.AR_OVERLAY,
            trigger=TriggerMode.PINCH,
            mirror_hud=True,
            pinch_debounce_frames=1,
            key_cooldown_ms=10,
            press_flash_ms=400,
        ),
        layout=layout,
    )
    output = create_output_backend(OutputConfig(mode=OutputMode.PREVIEW))
    renderer = load_hud_renderer(prefer_opencv=True)
    render_state_cls, write_png = load_hud_helpers()

    script = (
        [_make_demo_hand(layout, Handedness.LEFT, "SHIFT", 0, pinch_ratio=0.18)],
        [_make_demo_hand(layout, Handedness.RIGHT, "H", 50, pinch_ratio=0.18)],
        [_make_demo_hand(layout, Handedness.RIGHT, "H", 100, pinch_ratio=0.55)],
        [_make_demo_hand(layout, Handedness.RIGHT, "I", 150, pinch_ratio=0.18)],
        [_make_demo_hand(layout, Handedness.RIGHT, "I", 200, pinch_ratio=0.55)],
        [
            _make_demo_hand(layout, Handedness.LEFT, "F", 250, pinch_ratio=0.40),
            _make_demo_hand(layout, Handedness.RIGHT, "J", 250, pinch_ratio=0.60),
        ],
    )

    last_rgb: np.ndarray | None = None
    last_hands: list[HandObservation] = []
    with sensor, output:
        for step_idx, raw_hands in enumerate(script):
            frame = sensor.read()
            assert frame is not None and frame.rgb is not None
            last_rgb = frame.rgb
            if step_idx == len(script) - 1 and trigger == TriggerMode.DWELL:
                engine.set_trigger(TriggerMode.DWELL)
            smoothed = smoother.smooth(raw_hands, step_idx * 50)
            events = engine.update(smoothed, step_idx * 50)
            for event in events:
                output.emit(event)
            last_hands = smoothed

        visual = engine.get_visual_state()
        snap = output.snapshot()

    assert last_rgb is not None
    hud_state = render_state_cls(
        visual=visual,
        layout=layout,
        buffer=snap,
        hands=last_hands,
        fps=30.0,
        mirror_hud=True,
        notice="Demo render (synthetic)",
    )
    rendered = renderer.render(last_rgb, hud_state)
    saved_path = write_png(output_path, rendered)
    return {
        "output_path": str(saved_path),
        "width": int(rendered.shape[1]),
        "height": int(rendered.shape[0]),
        "bytes_written": saved_path.stat().st_size,
        "renderer_backend": renderer.backend,
        "typed_text": snap.text,
        "hovered_key_ids": list(visual.hovered_key_ids),
        "pressed_key_ids": list(visual.pressed_key_ids),
        "mode": visual.mode.value,
        "trigger": visual.trigger.value,
    }
