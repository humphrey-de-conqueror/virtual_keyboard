"""Single CLI entrypoint for virtual_keyboard (`run`, `demo-render`, `doctor`, `domains`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from virtual_keyboard import __version__
from virtual_keyboard.app import VirtualKeyboardApp, render_demo_frame
from virtual_keyboard.config import load_config, repo_root
from virtual_keyboard.hand_tracking.api import (
    HandTrackerUnavailableError,
    ensure_hand_landmarker_model,
    list_hand_trackers,
)
from virtual_keyboard.key_output.api import OutputConfig, OutputMode, list_output_backends
from virtual_keyboard.sensing.api import discover_cameras, list_sensor_backends
from virtual_keyboard.typing_engine.api import (
    TriggerMode,
    TypingModeName,
    list_typing_modes,
)
from virtual_keyboard.word_decoding.api import list_lexicon_backends


def _emit(payload: dict[str, Any], *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(text)


def _discover_domain_metadata() -> list[dict[str, Any]]:
    pkg_dir = repo_root() / "src" / "virtual_keyboard"
    domains: list[dict[str, Any]] = []
    if not pkg_dir.is_dir():
        return domains
    for meta_file in sorted(pkg_dir.glob("*/metadata.json")):
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        domains.append(
            {
                "name": data.get("name", meta_file.parent.name),
                "version": data.get("version", ""),
                "deployment_mode": data.get("deployment", {}).get("mode", ""),
                "exports": data.get("exports", {}),
                "dependencies": data.get("dependencies", []),
                "path": str(meta_file.parent.relative_to(repo_root()).as_posix()),
            }
        )
    domains.sort(key=lambda item: item["name"])
    return domains


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _cmd_domains(args: argparse.Namespace) -> int:
    domains = _discover_domain_metadata()
    payload = {"count": len(domains), "domains": domains}
    lines = [f"Discovered {len(domains)} domain(s):"]
    for dom in domains:
        lines.append(f"  - {dom['name']} v{dom['version']} ({dom['deployment_mode']})")
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    deps = {
        name: _module_available(name)
        for name in ("numpy", "cv2", "mediapipe", "wordfreq", "pynput")
    }
    try:
        model_path = ensure_hand_landmarker_model(cfg.tracking.model_path, auto_download=False)
        model_cached = True
        model_location = str(model_path)
    except HandTrackerUnavailableError:
        model_cached = False
        model_location = str(Path.home() / ".cache" / "virtual_keyboard" / "hand_landmarker.task")

    cameras = discover_cameras()
    cameras_payload = [
        {
            "index": cam.index,
            "device_path": cam.device_path,
            "name": cam.name,
            "readable": cam.readable,
            "is_capture": cam.is_capture,
        }
        for cam in cameras
    ]
    if cameras:
        cam_items = []
        for cam in cameras:
            cap_tag = (
                "capture"
                if cam.is_capture is True
                else ("non-capture" if cam.is_capture is False else "unknown")
            )
            perm_tag = "ok" if cam.readable else "no-perm"
            label = f"{cam.device_path}"
            if cam.name:
                label += f" ({cam.name})"
            cam_items.append(f"{label} [{cap_tag}, {perm_tag}]")
        cameras_text = "; ".join(cam_items)
    else:
        cameras_text = "none detected"

    payload = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": sys.platform,
        "config_source": cfg.config_source,
        "dependencies": deps,
        "model_cache": {"cached": model_cached, "path": model_location},
        "cameras": cameras_payload,
        "backends": {
            "sensors": list(list_sensor_backends()),
            "trackers": list(list_hand_trackers()),
            "typing_modes": list(list_typing_modes()),
            "lexicons": list(list_lexicon_backends()),
            "outputs": list(list_output_backends()),
        },
        "default_output_mode": cfg.output.mode.value,
    }
    lines = [
        f"virtual-keyboard v{__version__} (Python {payload['python']}, {sys.platform})",
        f"Config source: {cfg.config_source}",
        f"Default output mode: {cfg.output.mode.value} (safe preview default)",
        "Optional packages: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in deps.items()),
        f"Model cache: {'cached' if model_cached else 'missing'} ({model_location})",
        f"Cameras: {cameras_text}",
        f"Sensors: {', '.join(payload['backends']['sensors'])}",
        f"Trackers: {', '.join(payload['backends']['trackers'])}",
        f"Typing modes: {', '.join(payload['backends']['typing_modes'])}",
        f"Lexicons: {', '.join(payload['backends']['lexicons'])}",
        f"Outputs: {', '.join(payload['backends']['outputs'])}",
    ]
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_demo_render(args: argparse.Namespace) -> int:
    trigger = TriggerMode(args.trigger)
    summary = render_demo_frame(
        args.output,
        width=args.width,
        height=args.height,
        trigger=trigger,
    )
    text = (
        f"Rendered demo HUD to {summary['output_path']} "
        f"({summary['width']}x{summary['height']}, {summary['bytes_written']} bytes, "
        f"backend={summary['renderer_backend']}, typed={summary['typed_text']!r})"
    )
    _emit(summary, as_json=args.json, text=text)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sensor_cfg = cfg.sensor
    if args.backend is not None:
        sensor_cfg = replace(sensor_cfg, backend=args.backend)
    if args.camera is not None:
        sensor_cfg = replace(sensor_cfg, camera_index=args.camera, auto_fallback_camera=False)
    if args.video is not None:
        sensor_cfg = replace(sensor_cfg, video_path=args.video)
        if args.backend is None:
            sensor_cfg = replace(sensor_cfg, backend="video")

    tracking_cfg = cfg.tracking
    if args.tracker is not None:
        tracking_cfg = replace(tracking_cfg, backend=args.tracker)
    if args.delegate is not None:
        tracking_cfg = replace(tracking_cfg, delegate=args.delegate)
    if args.model_path is not None:
        tracking_cfg = replace(tracking_cfg, model_path=args.model_path)

    typing_cfg = cfg.typing
    if args.mode is not None:
        typing_cfg = replace(typing_cfg, mode=TypingModeName(args.mode))
    if args.trigger is not None:
        typing_cfg = replace(typing_cfg, trigger=TriggerMode(args.trigger))

    output_mode = OutputMode.OS if args.inject else cfg.output.mode
    output_cfg = OutputConfig(mode=output_mode, max_buffer_chars=cfg.output.max_buffer_chars)

    effective_cfg = replace(
        cfg,
        sensor=sensor_cfg,
        tracking=tracking_cfg,
        typing=typing_cfg,
        output=output_cfg,
    )
    app = VirtualKeyboardApp(effective_cfg)
    snapshot = app.run(max_frames=args.max_frames, headless=args.headless)
    payload = {
        "text": snapshot.text,
        "event_count": snapshot.event_count,
        "mode": snapshot.mode.value,
        "paused": snapshot.paused,
        "is_live_os_input": snapshot.is_live_os_input,
        "notice": app.notice,
    }
    text = (
        f"Exited cleanly (output={snapshot.mode.value}, "
        f"events={snapshot.event_count}, text={snapshot.text!r})"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="virtual-keyboard",
        description="Air virtual keyboard with pluggable webcam / IR / depth sensors.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_domains = sub.add_parser("domains", help="List domain packages and metadata exports.")
    p_domains.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_domains.set_defaults(handler=_cmd_domains)

    p_doctor = sub.add_parser("doctor", help="Inspect optional deps, model cache, and backends.")
    p_doctor.add_argument("--config", type=str, default=None, help="Path to TOML config file.")
    p_doctor.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_doctor.set_defaults(handler=_cmd_doctor)

    p_demo = sub.add_parser(
        "demo-render", help="Render a synthetic Phase 1 HUD preview PNG without a webcam."
    )
    p_demo.add_argument("output", nargs="?", default="demo_hud.png", help="Output PNG path.")
    p_demo.add_argument("--width", type=int, default=1280, help="Frame width in pixels.")
    p_demo.add_argument("--height", type=int, default=720, help="Frame height in pixels.")
    p_demo.add_argument(
        "--trigger",
        choices=[t.value for t in TriggerMode],
        default=TriggerMode.PINCH.value,
        help="Trigger mode indicator to display.",
    )
    p_demo.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_demo.set_defaults(handler=_cmd_demo_render)

    p_run = sub.add_parser("run", help="Launch the virtual keyboard runtime loop.")
    p_run.add_argument("--config", type=str, default=None, help="Path to TOML config file.")
    p_run.add_argument("--backend", type=str, default=None, help="Sensor backend name.")
    p_run.add_argument("--tracker", type=str, default=None, help="Hand tracker backend name.")
    p_run.add_argument("--camera", type=int, default=None, help="Webcam device index.")
    p_run.add_argument("--video", type=str, default=None, help="Path to input video file.")
    p_run.add_argument(
        "--mode",
        choices=[m.value for m in TypingModeName],
        default=None,
        help="Typing mode.",
    )
    p_run.add_argument(
        "--trigger",
        choices=[t.value for t in TriggerMode],
        default=None,
        help="AR overlay trigger mode.",
    )
    p_run.add_argument("--delegate", choices=["cpu", "gpu"], default=None, help="Tracker delegate.")
    p_run.add_argument("--model-path", type=str, default=None, help="Local model bundle path.")
    p_run.add_argument(
        "--inject",
        action="store_true",
        help="Opt into live OS keystroke injection (default is safe preview-only).",
    )
    p_run.add_argument("--headless", action="store_true", help="Run without opening a GUI window.")
    p_run.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    p_run.set_defaults(handler=_cmd_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
