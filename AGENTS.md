# AGENTS.md — `virtual_keyboard` Project Map

> Agent front door following [Agentic-Friendly-Framework](https://github.com/humphrey-de-conqueror/Agentic-Friendly-Framework).
> Read this map first, then read the target domain's `metadata.json` before editing code.

## Project Identity & Form

- **Project:** `virtual_keyboard` — air virtual keyboard using a standard RGB webcam first, with pluggable sensor/tracker contracts for future IR and depth cameras.
- **Form (§22):** **Tool** (local Python desktop app with a CLI entrypoint, optional OS keystroke injection, and an unconstrained OpenCV HUD consumer).
- **Stack & Domains Root (§1):** Python `>=3.10` managed with [`uv`](https://docs.astral.sh/uv/) (`.python-version`, `uv.lock`, PEP 735 `[dependency-groups]`), PEP 517 `src`-layout ⇒ domains live under `src/virtual_keyboard/<domain>/`. Never create a repo-root `domains/` folder or a global `/tests/` folder.

## Planned Domain Map & Dependency Graph

Domains are created incrementally per `BACKLOG.md` (no empty scaffold directories):

| Domain | Owns | Depends On (`api/` only) | Target Milestone |
|---|---|---|---|
| `sensing` | `SensorBackend` protocol, `WebcamSensor`, `VideoFileSensor`, `SyntheticSensor`, `IRDepthSensorBase` | *(none)* | Milestone 1 (DONE) |
| `hand_tracking` | `HandTracker` protocol, `OneEuroFilter`, `HandSmoother`, `MediaPipeHandTracker` (Tasks API) | `sensing` | Milestone 2 (DONE) |
| `keyboard_layout` | Normalized QWERTY geometry, hit-testing with hysteresis, finger-to-key map, nearest-key queries | *(none)* | Milestone 3 (DONE) |
| `word_decoding` | 2D spatial Gaussian emission, finger-column prior, `wordfreq` beam-search decoder + fallback lexicon | `keyboard_layout` | Milestone 7 (DONE) |
| `typing_engine` | Phase 1 `AROverlayEngine` (pinch/dwell) & Phase 2 `AirTouchEngine` (home-row anchor + 10-finger strikes) | `hand_tracking`, `keyboard_layout`, `word_decoding` | Milestone 4 & 8 (DONE) |
| `key_output` | `TextBuffer`, `PreviewOnlyAdapter` (default), opt-in `PynputOSAdapter` | `typing_engine` | Milestone 5 (DONE) |

```text
sensing ──► hand_tracking ──┐
                            ├──► typing_engine ──► key_output
keyboard_layout ────────────┤         ▲
       └──► word_decoding ──┘         │
                              clients/hud & cli.py (consumers)
```

## Where Things Live

- `src/virtual_keyboard/<domain>/` — Canonical domain packages (`api/`, `metadata.json`, co-located `tests/`, optional `entities/`, `repositories/`, `infrastructure/` only when needed, no `app/` wrapper).
- `clients/hud/` — *(Milestone 6, DONE)* Unconstrained OpenCV HUD UI consumer (with pure-NumPy + stdlib PNG fallback for headless environments). Calls domain `api/` only; domains never import `clients/`.
- `src/virtual_keyboard/cli.py`, `app.py`, `config.py` — *(Milestone 6, DONE)* Single CLI entrypoint (`run`, `demo-render`, `doctor`, `domains` with `--json`), runtime loop, and TOML seed loader.
- `docs/ir_and_depth_sensors.md` — Extension guide for RealSense, grayscale/stereo IR cameras, and native 3D hand trackers (Ultraleap).
- `pyproject.toml`, `uv.lock`, `.python-version` — `uv`-managed project metadata, locked dependency graph, and default Python version (`3.12`).
- `scripts/` — CLI/ops tools only (currently `validate_architecture.py`). Never mix UI code into `scripts/`.
- `config.example.toml` — Seed configuration (§19) with sane defaults so fresh checkouts boot without manual editing.
- `BACKLOG.md` — Single source of truth for goals, passing criteria, and Milestone 0–8 queue.
- `logbook.md` — Architectural decisions, dead-ends, and lessons learned (§14.4).
- `README.md` — Single human-facing front door (§20).
- `.github/workflows/ci.yml` — CI gatekeeper (`astral-sh/setup-uv`, `uv sync --frozen`, validator self-test, metadata/boundary check, Ruff, pytest).

## Fast Test Loop & CI

Run locally for the domain(s) you change (full suite runs in CI):

```bash
uv sync --extra vision-headless --extra decoding
uv run --no-sync python scripts/validate_architecture.py
uv run --no-sync ruff check .
uv run --no-sync pytest src/virtual_keyboard/<domain>/tests -v
uv run --no-sync virtual-keyboard demo-render /tmp/demo_hud.png --json
```

Validator self-test:

```bash
uv run --no-sync python scripts/validate_architecture.py --self-test
```

## Locked Architectural & Runtime Invariants

- **Modern MediaPipe Tasks API only:** `mediapipe>=1.0` removed legacy `mp.solutions.hands`. Use `mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.VIDEO` with strictly monotonic timestamps and GPU→CPU delegate fallback. Auto-cache `hand_landmarker.task` to `~/.cache/virtual_keyboard/` instead of committing binary blobs.
- **Unflipped inference, mirrored HUD:** Run hand tracking on the unflipped RGB frame so `Left`/`Right` handedness remains anatomically accurate; mirror `x` only when projecting onto the HUD (`x_hud = 1.0 - x_raw`).
- **Preview-Only safety default:** Default output mode is `preview`. OS keystroke injection (`pynput`) is strictly opt-in (`--inject` or `I` hotkey) with a clear `LIVE OS INPUT` indicator.

## Changing-Code Rules

1. **API-only boundaries (§2):** Cross-domain imports go strictly through `virtual_keyboard.<domain>.api`. Zero imports of another domain's `entities/`, `repositories/`, or `infrastructure/`.
2. **Append-only versioning (§3):** Never silently break a public `api/` contract; bump `metadata.json` `version` on meaningful contract/behavior changes.
3. **Metadata-first discoverability (§5):** Check `metadata.json` before editing or refactoring a domain.
4. **Optional deps per adapter (§4.4):** Keep heavy third-party libs (`opencv-python`, `mediapipe`, `wordfreq`, `pynput`) in `pyproject.toml` extras behind `infrastructure/` anti-corruption layers.
5. **Co-located tests (§11.2):** Unit + contract tests live in `src/virtual_keyboard/<domain>/tests/`. Assert `metadata.json` exports match real `api/` symbols.
6. **Failure escalation (§14):** Localize failure → check prior art → cap 2–3 focused attempts per hypothesis → change solution class or escalate; log dead-ends in `logbook.md`.
7. **Update this map (§20):** Keep `AGENTS.md` in sync whenever domain layout, dependencies, or commands change.
