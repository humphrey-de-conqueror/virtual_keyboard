"""Pure-stdlib Linux V4L2 camera device discovery (no OpenCV probing noise)."""

from __future__ import annotations

import os
import re
import struct
from collections.abc import Callable
from pathlib import Path

from virtual_keyboard.sensing.api.contracts import CameraDeviceInfo

_VIDEO_NODE_RE = re.compile(r"^video(\d+)$")

# Linux V4L2 VIDIOC_QUERYCAP constants (<linux/videodev2.h>)
_VIDIOC_QUERYCAP = 0x80685600
_QUERYCAP_STRUCT = struct.Struct("<16s32s32sIII12s")  # 104 bytes
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
_V4L2_CAP_DEVICE_CAPS = 0x80000000


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()


def _query_v4l2_caps(device_path: Path) -> tuple[str | None, bool | None]:
    """Query V4L2 card name and capture capability without touching OpenCV."""
    fd: int | None = None
    try:
        import fcntl

        flags = os.O_NONBLOCK
        try:
            fd = os.open(device_path, os.O_RDWR | flags)
        except PermissionError:
            fd = os.open(device_path, os.O_RDONLY | flags)

        buf = bytearray(_QUERYCAP_STRUCT.size)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
        _driver, card_raw, _bus, _version, caps, dev_caps, _reserved = _QUERYCAP_STRUCT.unpack(buf)
        effective_caps = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
        is_capture = bool(
            effective_caps & (_V4L2_CAP_VIDEO_CAPTURE | _V4L2_CAP_VIDEO_CAPTURE_MPLANE)
        )
        card_name = _decode_cstr(card_raw) or None
        return (card_name, is_capture)
    except (ImportError, OSError, ValueError):
        return (None, None)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_sysfs_name(sysfs_root: Path, index: int) -> str:
    name_file = sysfs_root / f"video{index}" / "name"
    try:
        if name_file.is_file():
            return name_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""
    return ""


def _default_access_check(device_path: Path) -> bool:
    return os.access(device_path, os.R_OK | os.W_OK)


def discover_cameras(
    *,
    max_index: int = 16,
    dev_dir: Path | None = None,
    sysfs_dir: Path | None = None,
    query_caps_fn: Callable[[Path], tuple[str | None, bool | None]] | None = None,
    access_fn: Callable[[Path], bool] | None = None,
) -> tuple[CameraDeviceInfo, ...]:
    """Enumerate Linux ``/dev/video*`` nodes with sysfs names and V4L2 capture flags."""
    if max_index < 0:
        raise ValueError(f"max_index must be >= 0, got {max_index}")

    dev_root = dev_dir if dev_dir is not None else Path("/dev")
    sysfs_root = sysfs_dir if sysfs_dir is not None else Path("/sys/class/video4linux")
    caps_probe = query_caps_fn or _query_v4l2_caps
    can_access = access_fn or _default_access_check

    if not dev_root.is_dir():
        return ()

    candidates: list[tuple[int, Path]] = []
    try:
        entries = list(dev_root.iterdir())
    except OSError:
        return ()

    for entry in entries:
        match = _VIDEO_NODE_RE.match(entry.name)
        if not match:
            continue
        idx = int(match.group(1))
        if 0 <= idx <= max_index:
            candidates.append((idx, entry))

    candidates.sort(key=lambda item: item[0])
    devices: list[CameraDeviceInfo] = []
    for idx, node_path in candidates:
        name = _read_sysfs_name(sysfs_root, idx)
        readable = bool(can_access(node_path))
        is_capture: bool | None = None
        if readable:
            card_name, is_capture = caps_probe(node_path)
            if not name and card_name:
                name = card_name
        devices.append(
            CameraDeviceInfo(
                index=idx,
                device_path=str(node_path),
                name=name,
                readable=readable,
                is_capture=is_capture,
            )
        )
    return tuple(devices)
