"""Unit tests for pure-stdlib PNG I/O and HudRenderer (NumPy fallback + optional OpenCV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clients.hud import HudRenderer, HudRenderState, is_valid_png, write_png
from virtual_keyboard.hand_tracking.api import LANDMARK_COUNT, Handedness, HandObservation, Point3D
from virtual_keyboard.key_output.api import BufferSnapshot, OutputMode
from virtual_keyboard.keyboard_layout.api import get_qwerty_layout
from virtual_keyboard.typing_engine.api import (
    FingerCursorState,
    ModeVisualState,
    TriggerMode,
    TypingModeName,
)


def _sample_state(
    *,
    mode: OutputMode = OutputMode.PREVIEW,
    paused: bool = False,
    trigger: TriggerMode = TriggerMode.PINCH,
    candidates: tuple[str, ...] = (),
) -> HudRenderState:
    layout = get_qwerty_layout()
    lms = tuple(Point3D(0.3 + i * 0.01, 0.5 + (i % 4) * 0.03, 0.0) for i in range(LANDMARK_COUNT))
    hand = HandObservation(handedness=Handedness.LEFT, landmarks_image=lms, timestamp_ms=100)
    visual = ModeVisualState(
        mode=TypingModeName.AR_OVERLAY,
        trigger=trigger,
        hud_rect=layout.default_hud_rect,
        shift_active=True,
        cursors=(
            FingerCursorState(
                handedness=Handedness.LEFT,
                frame_x=0.5,
                frame_y=0.6,
                hovered_key_id="F",
                is_pinching=True,
                pinch_progress=0.8,
                dwell_progress=0.6,
            ),
        ),
        hovered_key_ids=("F",),
        pressed_key_ids=("H",),
        candidates=candidates,
    )
    buf = BufferSnapshot(
        text="Hi",
        current_word="Hi",
        mode=mode,
        paused=paused,
        event_count=2,
    )
    return HudRenderState(
        visual=visual,
        layout=layout,
        buffer=buf,
        hands=(hand,),
        fps=29.5,
        mirror_hud=True,
        notice="Test",
    )


def test_write_png_and_validation(tmp_path: Path) -> None:
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[:, :16] = (200, 40, 20)
    out = write_png(tmp_path / "nested" / "img.png", rgb)
    assert is_valid_png(out) == (True, 32, 24)
    assert is_valid_png(tmp_path / "missing.png") == (False, 0, 0)

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not-a-png")
    assert is_valid_png(bad) == (False, 0, 0)

    with pytest.raises(ValueError, match="uint8 RGB"):
        write_png(tmp_path / "invalid.png", np.zeros((10, 10), dtype=np.uint8))


def test_hud_renderer_numpy_fallback_mirrors_and_updates_badges() -> None:
    renderer = HudRenderer(prefer_opencv=False)
    assert renderer.backend == "numpy"

    base = np.zeros((180, 320, 3), dtype=np.uint8)
    # Mark left edge bright red; mirrored HUD must move it to the right edge.
    base[:, 0:4] = (255, 0, 0)

    preview_img = renderer.render(base, _sample_state(mode=OutputMode.PREVIEW))
    live_img = renderer.render(
        base,
        _sample_state(
            mode=OutputMode.OS,
            trigger=TriggerMode.DWELL,
            candidates=("hello", "help", "held"),
        ),
    )
    paused_img = renderer.render(base, _sample_state(mode=OutputMode.OS, paused=True))

    assert preview_img.shape == (180, 320, 3)
    assert preview_img.dtype == np.uint8
    assert not np.array_equal(preview_img, live_img)
    assert not np.array_equal(live_img, paused_img)
    # Original red strip near x=0 is mirrored to near x=319 (top area outside HUD bars).
    assert int(preview_img[0, 318, 0]) > 200
    assert int(preview_img[0, 2, 0]) < 10

    with pytest.raises(ValueError, match="uint8 RGB"):
        renderer.render(np.zeros((10, 10), dtype=np.uint8), _sample_state())


def test_hud_renderer_opencv_backend_smoke() -> None:
    pytest.importorskip("cv2")
    renderer = HudRenderer(prefer_opencv=True)
    assert renderer.backend == "opencv"

    base = np.full((360, 640, 3), 30, dtype=np.uint8)
    out = renderer.render(
        base,
        _sample_state(mode=OutputMode.PREVIEW, candidates=("hello", "world")),
    )
    assert out.shape == (360, 640, 3)
    assert out.dtype == np.uint8
    assert not np.array_equal(out, base)
