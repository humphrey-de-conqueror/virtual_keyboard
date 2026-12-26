"""Seed configuration loader mapping TOML files onto domain API configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from virtual_keyboard.hand_tracking.api import FilterConfig, TrackerConfig
from virtual_keyboard.key_output.api import OutputConfig, OutputMode
from virtual_keyboard.sensing.api import SensorConfig
from virtual_keyboard.typing_engine.api import (
    AirTouchConfig,
    TriggerMode,
    TypingConfig,
    TypingModeName,
)
from virtual_keyboard.word_decoding.api import DecoderConfig

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration composed from domain API config DTOs."""

    sensor: SensorConfig = SensorConfig()
    tracking: TrackerConfig = TrackerConfig()
    filter: FilterConfig = FilterConfig()
    typing: TypingConfig = TypingConfig()
    decoder: DecoderConfig = DecoderConfig()
    output: OutputConfig = OutputConfig(mode=OutputMode.PREVIEW)
    config_source: str = "defaults"


def repo_root() -> Path:
    """Resolve the repository root relative to this package file."""
    return Path(__file__).resolve().parents[2]


def find_default_config_path() -> Path | None:
    """Return the first existing seed or local config file."""
    for candidate in (
        Path("config.local.toml"),
        Path("config.example.toml"),
        repo_root() / "config.local.toml",
        repo_root() / "config.example.toml",
    ):
        if candidate.is_file():
            return candidate
    return None


def _parse_toml(path: Path) -> dict[str, Any]:
    if tomllib is None:
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load configuration from explicit TOML path, local/seed defaults, or built-ins."""
    if config_path is not None:
        target = Path(config_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"Config file not found: {target}")
        data = _parse_toml(target)
        source = str(target)
    else:
        found = find_default_config_path()
        if found is None:
            return AppConfig()
        data = _parse_toml(found)
        source = str(found)

    s_raw = data.get("sensor", {})
    t_raw = data.get("tracking", {})
    f_raw = data.get("filter", {})
    ty_raw = data.get("typing", {})
    at_raw = data.get("air_touch", {})
    d_raw = data.get("decoder", {})
    o_raw = data.get("output", {})

    mirror_hud = bool(s_raw.get("mirror_hud", True))
    sensor_cfg = SensorConfig(
        backend=str(s_raw.get("backend", "webcam")),
        camera_index=int(s_raw.get("camera_index", 0)),
        video_path=str(s_raw.get("video_path", "")),
        width=int(s_raw.get("width", 1280)),
        height=int(s_raw.get("height", 720)),
        fps=int(s_raw.get("fps", 30)),
        mirror_hud=mirror_hud,
    )
    tracking_cfg = TrackerConfig(
        backend=str(t_raw.get("backend", "mediapipe")),
        num_hands=int(t_raw.get("num_hands", 2)),
        delegate=str(t_raw.get("delegate", "cpu")),
        model_path=str(t_raw.get("model_path", "")),
        min_detection_confidence=float(t_raw.get("min_detection_confidence", 0.5)),
        min_presence_confidence=float(t_raw.get("min_presence_confidence", 0.5)),
        min_tracking_confidence=float(t_raw.get("min_tracking_confidence", 0.5)),
    )
    filter_cfg = FilterConfig(
        min_cutoff=float(f_raw.get("min_cutoff", 1.5)),
        beta=float(f_raw.get("beta", 0.02)),
        d_cutoff=float(f_raw.get("d_cutoff", 1.0)),
        lost_reset_ms=int(f_raw.get("lost_reset_ms", 300)),
        enabled=bool(f_raw.get("enabled", True)),
    )
    air_touch_cfg = AirTouchConfig(
        calibration_hold_ms=int(at_raw.get("calibration_hold_ms", 1500)),
        drift_alpha=float(at_raw.get("drift_alpha", 0.03)),
        strike_vel_threshold=float(at_raw.get("strike_vel_threshold", 0.35)),
        flexion_delta_deg=float(at_raw.get("flexion_delta_deg", 12.0)),
        refractory_ms=int(at_raw.get("refractory_ms", 180)),
        auto_calibrate=bool(at_raw.get("auto_calibrate", True)),
        idle_stability_threshold=float(at_raw.get("idle_stability_threshold", 0.02)),
        thumb_space_vel_threshold=float(at_raw.get("thumb_space_vel_threshold", 0.30)),
        commit_on_space=bool(at_raw.get("commit_on_space", True)),
    )
    decoder_cfg = DecoderConfig(
        backend=str(d_raw.get("backend", "auto")),
        language=str(d_raw.get("language", "en")),
        lexicon_size=int(d_raw.get("lexicon_size", 30000)),
        sigma_x=float(d_raw.get("sigma_x", 0.055)),
        sigma_y=float(d_raw.get("sigma_y", 0.11)),
        finger_bonus=float(d_raw.get("finger_bonus", 1.2)),
        hand_mismatch_penalty=float(d_raw.get("hand_mismatch_penalty", 1.5)),
        prior_weight=float(d_raw.get("prior_weight", 0.5)),
        beam_width=int(d_raw.get("beam_width", 32)),
        top_k=int(d_raw.get("top_k", 3)),
        include_raw_fallback=bool(d_raw.get("include_raw_fallback", True)),
    )
    typing_cfg = TypingConfig(
        mode=TypingModeName(str(ty_raw.get("mode", TypingModeName.AR_OVERLAY.value)).lower()),
        trigger=TriggerMode(str(ty_raw.get("trigger", TriggerMode.PINCH.value)).lower()),
        mirror_hud=mirror_hud,
        pinch_press_ratio=float(ty_raw.get("pinch_press_ratio", 0.28)),
        pinch_release_ratio=float(ty_raw.get("pinch_release_ratio", 0.38)),
        pinch_debounce_frames=int(ty_raw.get("pinch_debounce_frames", 2)),
        key_cooldown_ms=int(ty_raw.get("key_cooldown_ms", 220)),
        dwell_ms=int(ty_raw.get("dwell_ms", 550)),
        air_touch=air_touch_cfg,
        decoder=decoder_cfg,
    )
    output_cfg = OutputConfig(
        mode=str(o_raw.get("mode", OutputMode.PREVIEW.value)),
    )
    return AppConfig(
        sensor=sensor_cfg,
        tracking=tracking_cfg,
        filter=filter_cfg,
        typing=typing_cfg,
        decoder=decoder_cfg,
        output=output_cfg,
        config_source=source,
    )
