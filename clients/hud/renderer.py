"""Translucent HUD renderer consuming only domain public API contracts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from virtual_keyboard.hand_tracking.api import HAND_CONNECTIONS, HandObservation
from virtual_keyboard.key_output.api import BufferSnapshot
from virtual_keyboard.keyboard_layout.api import KeyboardLayout, project_to_frame
from virtual_keyboard.typing_engine.api import ModeVisualState, TriggerMode

# RGB palette
_BG_DARK = (18, 22, 30)
_KEY_NORMAL = (42, 49, 64)
_KEY_SHIFT_ON = (66, 98, 178)
_KEY_HOVER = (70, 148, 210)
_KEY_PRESSED = (52, 200, 128)
_KEY_BORDER = (130, 145, 175)
_TEXT_LIGHT = (240, 244, 250)
_TEXT_MUTED = (180, 192, 212)
_BADGE_PREVIEW = (38, 148, 92)
_BADGE_PAUSED = (212, 152, 38)
_BADGE_LIVE = (210, 52, 52)
_CANDIDATE_BG = (46, 56, 76)
_SKELETON_LINE = (110, 220, 255)
_SKELETON_DOT = (255, 210, 90)
_CURSOR_IDLE = (120, 220, 255)
_CURSOR_PINCH = (60, 240, 140)
_CURSOR_DWELL = (255, 200, 70)


@dataclass(frozen=True)
class HudRenderState:
    """Immutable snapshot passed from the app loop to ``HudRenderer``."""

    visual: ModeVisualState
    layout: KeyboardLayout
    buffer: BufferSnapshot
    hands: Sequence[HandObservation] = ()
    fps: float = 0.0
    mirror_hud: bool = True
    notice: str = ""


def _blend_rect_numpy(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
    border: tuple[int, int, int] | None = None,
) -> None:
    h, w = canvas.shape[:2]
    cx1 = max(0, min(w, x1))
    cy1 = max(0, min(h, y1))
    cx2 = max(0, min(w, x2))
    cy2 = max(0, min(h, y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return
    region = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    blended = region * (1.0 - alpha) + tint * alpha
    canvas[cy1:cy2, cx1:cx2] = np.clip(blended, 0, 255).astype(np.uint8)
    if border is not None:
        t = 2
        b = np.array(border, dtype=np.uint8)
        canvas[cy1 : min(cy2, cy1 + t), cx1:cx2] = b
        canvas[max(cy1, cy2 - t) : cy2, cx1:cx2] = b
        canvas[cy1:cy2, cx1 : min(cx2, cx1 + t)] = b
        canvas[cy1:cy2, max(cx1, cx2 - t) : cx2] = b


def _draw_line_numpy(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    h, w = canvas.shape[:2]
    steps = max(abs(x2 - x1), abs(y2 - y1), 1)
    xs = np.linspace(x1, x2, steps + 1).round().astype(np.int32)
    ys = np.linspace(y1, y2, steps + 1).round().astype(np.int32)
    r = max(0, thickness // 2)
    c = np.array(color, dtype=np.uint8)
    for px, py in zip(xs, ys, strict=False):
        if -r <= px < w + r and -r <= py < h + r:
            canvas[max(0, py - r) : min(h, py + r + 1), max(0, px - r) : min(w, px + r + 1)] = c


def _draw_circle_numpy(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: tuple[int, int, int],
    *,
    fill: bool = True,
    thickness: int = 2,
    arc_fraction: float = 1.0,
) -> None:
    h, w = canvas.shape[:2]
    if radius <= 0:
        return
    c = np.array(color, dtype=np.uint8)
    if fill:
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)
        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)
        if y1 <= y0 or x1 <= x0:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        canvas[y0:y1, x0:x1][mask] = c
        return

    frac = max(0.0, min(1.0, arc_fraction))
    if frac <= 0.0:
        return
    samples = max(24, int(radius * 6 * frac))
    angles = np.linspace(-math.pi / 2.0, -math.pi / 2.0 + 2.0 * math.pi * frac, samples)
    r = max(0, thickness // 2)
    for ang in angles:
        px = int(round(cx + radius * math.cos(float(ang))))
        py = int(round(cy + radius * math.sin(float(ang))))
        if 0 <= px < w and 0 <= py < h:
            canvas[max(0, py - r) : min(h, py + r + 1), max(0, px - r) : min(w, px + r + 1)] = c


def _badge_info(buffer: BufferSnapshot) -> tuple[str, tuple[int, int, int]]:
    if buffer.is_live_os_input:
        return "LIVE OS INPUT", _BADGE_LIVE
    if buffer.paused:
        return "PAUSED", _BADGE_PAUSED
    return "PREVIEW", _BADGE_PREVIEW


def _load_optional_cv2(cv2_module: Any | None, prefer_opencv: bool) -> Any | None:
    if cv2_module is not None:
        return cv2_module
    if not prefer_opencv:
        return None
    try:
        import cv2
    except ImportError:
        return None
    return cv2


class HudRenderer:
    """Renders translucent virtual keyboard HUD over unflipped RGB camera frames."""

    def __init__(
        self,
        *,
        cv2_module: Any | None = None,
        prefer_opencv: bool = True,
    ) -> None:
        self._cv2 = _load_optional_cv2(cv2_module, prefer_opencv)

    @property
    def backend(self) -> str:
        return "opencv" if self._cv2 is not None else "numpy"

    def render(self, rgb_frame: np.ndarray, state: HudRenderState) -> np.ndarray:
        """Render HUD overlays and return a contiguous ``(H, W, 3)`` uint8 RGB image."""
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3 or rgb_frame.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB frame (H, W, 3), got shape={rgb_frame.shape}, "
                f"dtype={rgb_frame.dtype}"
            )
        canvas = (
            np.ascontiguousarray(rgb_frame[:, ::-1, :], dtype=np.uint8).copy()
            if state.mirror_hud
            else np.ascontiguousarray(rgb_frame, dtype=np.uint8).copy()
        )
        if self._cv2 is not None:
            self._render_opencv(canvas, state, self._cv2)
        else:
            self._render_numpy(canvas, state)
        return canvas

    def _render_opencv(self, canvas: np.ndarray, state: HudRenderState, cv2: Any) -> None:
        h, w = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def blend_rounded(
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            color: tuple[int, int, int],
            alpha: float,
            radius: int = 8,
            border: tuple[int, int, int] | None = None,
        ) -> None:
            overlay = canvas.copy()
            r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
            if r > 0:
                cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
                cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
                for cx, cy in (
                    (x1 + r, y1 + r),
                    (x2 - r, y1 + r),
                    (x1 + r, y2 - r),
                    (x2 - r, y2 - r),
                ):
                    cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
            else:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, canvas)
            if border is not None:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)

        # 1. Top text bar + status badge
        bar_h = max(62, int(h * 0.11))
        margin = max(12, int(w * 0.02))
        blend_rounded(margin, 12, w - margin, 12 + bar_h, _BG_DARK, 0.78, radius=10)

        badge_text, badge_color = _badge_info(state.buffer)
        badge_w = max(150, int(len(badge_text) * 12 + 32))
        bx1 = w - margin - badge_w - 12
        by1 = 22
        by2 = 12 + bar_h - 10
        blend_rounded(bx1, by1, w - margin - 12, by2, badge_color, 0.92, radius=8)
        cv2.putText(
            canvas,
            badge_text,
            (bx1 + 14, by1 + (by2 - by1) // 2 + 6),
            font,
            0.58,
            _TEXT_LIGHT,
            2,
            cv2.LINE_AA,
        )

        display_text = state.buffer.text.replace("\n", " / ")
        max_chars = max(20, int((bx1 - margin - 40) / 14))
        if len(display_text) > max_chars:
            display_text = "..." + display_text[-(max_chars - 3) :]
        if not display_text:
            if state.visual.mode.value == "air_touch" and not state.visual.calibrated:
                display_text = (
                    state.visual.status_message or "Hold hands steady or press [C] to calibrate..."
                )
            elif state.visual.mode.value == "air_touch":
                display_text = "Tap keys in mid-air (thumb = Space)..."
            else:
                display_text = "Type with pinch/dwell in AR overlay..."
            text_color = _TEXT_MUTED
        else:
            text_color = _TEXT_LIGHT
        cv2.putText(
            canvas,
            display_text + "_",
            (margin + 18, 12 + int(bar_h * 0.52)),
            font,
            0.72,
            text_color,
            2,
            cv2.LINE_AA,
        )

        meta_parts = [
            f"Mode: {state.visual.mode.value}",
            f"Trigger: {state.visual.trigger.value}",
            f"FPS: {state.fps:4.1f}",
        ]
        if state.visual.mode.value == "air_touch":
            cal_label = "ready" if state.visual.calibrated else "pending"
            meta_parts.append(f"Cal: {cal_label}")
        if state.notice:
            meta_parts.append(state.notice)
        meta_line = "  |  ".join(meta_parts)
        cv2.putText(
            canvas,
            meta_line,
            (margin + 18, 12 + bar_h - 12),
            font,
            0.48,
            _TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # 2. Optional candidate suggestions strip (Phase 2 ready)
        if state.visual.candidates:
            cand_y1 = 18 + bar_h
            cand_y2 = cand_y1 + 38
            slot_w = max(120, min(220, (w - 2 * margin) // max(1, len(state.visual.candidates))))
            for idx, word in enumerate(state.visual.candidates[:3]):
                cx1 = margin + idx * (slot_w + 10)
                border_col = _KEY_PRESSED if idx == 0 else _KEY_BORDER
                blend_rounded(
                    cx1,
                    cand_y1,
                    cx1 + slot_w,
                    cand_y2,
                    _CANDIDATE_BG,
                    0.84,
                    radius=8,
                    border=border_col,
                )
                cv2.putText(
                    canvas,
                    f"{idx + 1}: {word}",
                    (cx1 + 12, cand_y1 + 25),
                    font,
                    0.58,
                    _TEXT_LIGHT,
                    1,
                    cv2.LINE_AA,
                )

        # 3. Keyboard panel and keys
        hud_rect = state.visual.hud_rect
        px1 = int(round(hud_rect.x * w))
        py1 = int(round(hud_rect.y * h))
        px2 = int(round(hud_rect.x2 * w))
        py2 = int(round(hud_rect.y2 * h))
        blend_rounded(px1, py1, px2, py2, _BG_DARK, 0.46, radius=14, border=_KEY_BORDER)

        hovered = set(state.visual.hovered_key_ids)
        pressed = set(state.visual.pressed_key_ids)
        for key in state.layout.keys:
            fx1, fy1 = project_to_frame(key.rect.x, key.rect.y, hud_rect)
            fx2, fy2 = project_to_frame(key.rect.x2, key.rect.y2, hud_rect)
            kx1, ky1 = int(round(fx1 * w)), int(round(fy1 * h))
            kx2, ky2 = int(round(fx2 * w)), int(round(fy2 * h))
            if key.key_id in pressed:
                fill, alpha, border = _KEY_PRESSED, 0.88, _TEXT_LIGHT
            elif key.key_id in hovered:
                fill, alpha, border = _KEY_HOVER, 0.82, _TEXT_LIGHT
            elif key.key_id == "SHIFT" and state.visual.shift_active:
                fill, alpha, border = _KEY_SHIFT_ON, 0.86, _TEXT_LIGHT
            else:
                fill, alpha, border = _KEY_NORMAL, 0.72, _KEY_BORDER
            blend_rounded(kx1, ky1, kx2, ky2, fill, alpha, radius=6, border=border)

            label = key.shift_label if state.visual.shift_active else key.label
            font_scale = 0.52 if len(label) <= 2 else 0.42
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
            tx = kx1 + max(4, ((kx2 - kx1) - tw) // 2)
            ty = ky1 + ((ky2 - ky1) + th) // 2
            cv2.putText(canvas, label, (tx, ty), font, font_scale, _TEXT_LIGHT, 1, cv2.LINE_AA)

        # 4. Hand skeleton (mirrored X when mirror_hud is True)
        for hand in state.hands:
            pts_px = [
                (
                    int(round(((1.0 - pt.x) if state.mirror_hud else pt.x) * w)),
                    int(round(pt.y * h)),
                )
                for pt in hand.landmarks_image
            ]
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, pts_px[a], pts_px[b], _SKELETON_LINE, 2, cv2.LINE_AA)
            for px, py in pts_px:
                cv2.circle(canvas, (px, py), 4, _SKELETON_DOT, -1, cv2.LINE_AA)

        # 5. Fingertip cursors with pinch / dwell ring
        for cursor in state.visual.cursors:
            cx = int(round(cursor.frame_x * w))
            cy = int(round(cursor.frame_y * h))
            if state.visual.trigger == TriggerMode.DWELL:
                cv2.circle(canvas, (cx, cy), 18, _CURSOR_IDLE, 2, cv2.LINE_AA)
                if cursor.dwell_progress > 0.0:
                    end_angle = -90 + int(round(360.0 * cursor.dwell_progress))
                    cv2.ellipse(
                        canvas, (cx, cy), (22, 22), 0, -90, end_angle, _CURSOR_DWELL, 3, cv2.LINE_AA
                    )
            else:
                ring_r = int(round(26 - 14 * cursor.pinch_progress))
                ring_color = _CURSOR_PINCH if cursor.is_pinching else _CURSOR_IDLE
                cv2.circle(canvas, (cx, cy), max(8, ring_r), ring_color, 3, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 5, ring_color, -1, cv2.LINE_AA)

        # 6. Footer hotkey bar
        footer = (
            "[Q/ESC] Quit  [M] Mode  [T] Trigger  [C] Calibrate  [1-3] Word  "
            "[I] OS Input  [P] Pause"
        )
        blend_rounded(margin, h - 38, w - margin, h - 10, _BG_DARK, 0.72, radius=6)
        cv2.putText(canvas, footer, (margin + 14, h - 19), font, 0.48, _TEXT_MUTED, 1, cv2.LINE_AA)

    def _render_numpy(self, canvas: np.ndarray, state: HudRenderState) -> None:
        h, w = canvas.shape[:2]
        bar_h = max(62, int(h * 0.11))
        margin = max(12, int(w * 0.02))

        # 1. Top bar + status badge
        _blend_rect_numpy(canvas, margin, 12, w - margin, 12 + bar_h, _BG_DARK, 0.78, _KEY_BORDER)
        badge_text, badge_color = _badge_info(state.buffer)
        badge_w = max(150, int(len(badge_text) * 12 + 32))
        _blend_rect_numpy(
            canvas, w - margin - badge_w - 12, 22, w - margin - 12, bar_h + 2, badge_color, 0.92
        )

        # 2. Optional candidate strip
        if state.visual.candidates:
            cand_y1 = 18 + bar_h
            slot_w = max(120, min(220, (w - 2 * margin) // max(1, len(state.visual.candidates))))
            for idx, _ in enumerate(state.visual.candidates[:3]):
                cx1 = margin + idx * (slot_w + 10)
                border_col = _KEY_PRESSED if idx == 0 else _KEY_BORDER
                _blend_rect_numpy(
                    canvas,
                    cx1,
                    cand_y1,
                    cx1 + slot_w,
                    cand_y1 + 36,
                    _CANDIDATE_BG,
                    0.85,
                    border_col,
                )

        # 3. Keyboard panel + keys
        hud_rect = state.visual.hud_rect
        _blend_rect_numpy(
            canvas,
            int(round(hud_rect.x * w)),
            int(round(hud_rect.y * h)),
            int(round(hud_rect.x2 * w)),
            int(round(hud_rect.y2 * h)),
            _BG_DARK,
            0.48,
            _KEY_BORDER,
        )
        hovered = set(state.visual.hovered_key_ids)
        pressed = set(state.visual.pressed_key_ids)
        for key in state.layout.keys:
            fx1, fy1 = project_to_frame(key.rect.x, key.rect.y, hud_rect)
            fx2, fy2 = project_to_frame(key.rect.x2, key.rect.y2, hud_rect)
            if key.key_id in pressed:
                fill, alpha, border = _KEY_PRESSED, 0.88, _TEXT_LIGHT
            elif key.key_id in hovered:
                fill, alpha, border = _KEY_HOVER, 0.82, _TEXT_LIGHT
            elif key.key_id == "SHIFT" and state.visual.shift_active:
                fill, alpha, border = _KEY_SHIFT_ON, 0.86, _TEXT_LIGHT
            else:
                fill, alpha, border = _KEY_NORMAL, 0.72, _KEY_BORDER
            _blend_rect_numpy(
                canvas,
                int(round(fx1 * w)),
                int(round(fy1 * h)),
                int(round(fx2 * w)),
                int(round(fy2 * h)),
                fill,
                alpha,
                border,
            )

        # 4. Hand skeleton
        for hand in state.hands:
            pts_px = [
                (
                    int(round(((1.0 - pt.x) if state.mirror_hud else pt.x) * w)),
                    int(round(pt.y * h)),
                )
                for pt in hand.landmarks_image
            ]
            for a, b in HAND_CONNECTIONS:
                _draw_line_numpy(
                    canvas,
                    pts_px[a][0],
                    pts_px[a][1],
                    pts_px[b][0],
                    pts_px[b][1],
                    _SKELETON_LINE,
                    2,
                )
            for px, py in pts_px:
                _draw_circle_numpy(canvas, px, py, 4, _SKELETON_DOT, fill=True)

        # 5. Cursor rings
        for cursor in state.visual.cursors:
            cx = int(round(cursor.frame_x * w))
            cy = int(round(cursor.frame_y * h))
            if state.visual.trigger == TriggerMode.DWELL:
                _draw_circle_numpy(canvas, cx, cy, 18, _CURSOR_IDLE, fill=False, thickness=2)
                if cursor.dwell_progress > 0.0:
                    _draw_circle_numpy(
                        canvas,
                        cx,
                        cy,
                        22,
                        _CURSOR_DWELL,
                        fill=False,
                        thickness=3,
                        arc_fraction=cursor.dwell_progress,
                    )
            else:
                ring_r = max(8, int(round(26 - 14 * cursor.pinch_progress)))
                ring_color = _CURSOR_PINCH if cursor.is_pinching else _CURSOR_IDLE
                _draw_circle_numpy(canvas, cx, cy, ring_r, ring_color, fill=False, thickness=3)
                _draw_circle_numpy(canvas, cx, cy, 5, ring_color, fill=True)

        # 6. Footer bar
        _blend_rect_numpy(canvas, margin, h - 38, w - margin, h - 10, _BG_DARK, 0.72, _KEY_BORDER)
