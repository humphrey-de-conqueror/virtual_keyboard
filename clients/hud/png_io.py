"""Pure-stdlib RGB PNG writer and header validator for headless HUD rendering."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    body = chunk_type + data
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)


def write_png(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an 8-bit contiguous ``(H, W, 3)`` RGB NumPy array as a standard PNG file."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 RGB image with shape (H, W, 3), got shape={rgb.shape}, "
            f"dtype={rgb.dtype}"
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    height, width, _ = rgb.shape
    contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
    # Prepend PNG filter byte 0 (None) to each scanline.
    raw_rows = b"".join(b"\x00" + contiguous[row].tobytes() for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(raw_rows, level=6)
    payload = (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    out_path.write_bytes(payload)
    return out_path


def is_valid_png(path: str | Path) -> tuple[bool, int, int]:
    """Check PNG signature and parse ``(valid, width, height)`` from the IHDR chunk."""
    target = Path(path)
    if not target.is_file():
        return False, 0, 0
    header = target.read_bytes()[:24]
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        return False, 0, 0
    width, height = struct.unpack(">II", header[16:24])
    return (width > 0 and height > 0), width, height
