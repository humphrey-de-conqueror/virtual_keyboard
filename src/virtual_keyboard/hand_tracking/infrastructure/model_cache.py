"""Model bundle cache & auto-downloader for MediaPipe HandLandmarker."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from virtual_keyboard.hand_tracking.api.contracts import HandTrackerUnavailableError

MODEL_FILENAME = "hand_landmarker.task"
MIN_MODEL_BYTES = 1024

DEFAULT_MODEL_URLS: tuple[str, ...] = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
    "resolve/main/hand_landmarker.task",
)


def default_model_cache_path() -> Path:
    """Return the local cache path for ``hand_landmarker.task``."""
    override = os.environ.get("VIRTUAL_KEYBOARD_CACHE_DIR", "").strip()
    cache_dir = Path(override) if override else Path.home() / ".cache" / "virtual_keyboard"
    return cache_dir / MODEL_FILENAME


def ensure_hand_landmarker_model(
    model_path: str | Path = "",
    *,
    auto_download: bool = True,
    urls: Sequence[str] = DEFAULT_MODEL_URLS,
    timeout_s: float = 30.0,
) -> Path:
    """Resolve a local ``hand_landmarker.task`` path, downloading and caching if needed."""
    explicit = str(model_path).strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file() or path.stat().st_size == 0:
            raise HandTrackerUnavailableError(
                f"Specified hand_landmarker model does not exist or is empty: {path}"
            )
        return path

    target = default_model_cache_path()
    if target.is_file() and target.stat().st_size > MIN_MODEL_BYTES:
        return target

    if not auto_download:
        raise HandTrackerUnavailableError(
            f"MediaPipe model not cached at {target} and auto_download is disabled. "
            f"Download {MODEL_FILENAME} and pass --model-path <file>."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".task.tmp")
    errors: list[str] = []

    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                data = response.read()
            if len(data) <= MIN_MODEL_BYTES:
                raise ValueError(f"Downloaded payload too small ({len(data)} bytes)")
            tmp_path.write_bytes(data)
            os.replace(tmp_path, target)
            return target
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    joined = "; ".join(errors) if errors else "no URLs configured"
    raise HandTrackerUnavailableError(
        f"Failed to download {MODEL_FILENAME} to {target} ({joined}). "
        "Provide an offline bundle via --model-path <path>."
    )
