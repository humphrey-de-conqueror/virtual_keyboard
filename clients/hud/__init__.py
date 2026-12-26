"""OpenCV HUD consumer package (with pure-NumPy fallback for headless environments)."""

from clients.hud.png_io import is_valid_png, write_png
from clients.hud.renderer import HudRenderer, HudRenderState

__all__ = [
    "HudRenderState",
    "HudRenderer",
    "is_valid_png",
    "write_png",
]
