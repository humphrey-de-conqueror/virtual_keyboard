# Virtual Keyboard (`virtual_keyboard`)

A modular Python virtual air keyboard that starts with a standard RGB webcam and isolates sensor and tracking adapters so IR / depth cameras (e.g., Intel RealSense, Ultraleap, grayscale or stereo IR) can plug in later without changing the typing engines.

> Architecture follows [Agentic-Friendly-Framework](https://github.com/humphrey-de-conqueror/Agentic-Friendly-Framework).
> See [`AGENTS.md`](AGENTS.md) for the domain map and [`BACKLOG.md`](BACKLOG.md) for the Milestone 0–8 delivery plan.

## Modes (Phased Roadmap)

1. **Phase 1 — AR Overlay (Pinch / Dwell):** Mirrored webcam feed with a translucent QWERTY overlay. Hover with index fingertips and pinch thumb + index (scale-invariant with hysteresis/debounce/cooldown) or dwell to press.
2. **Phase 2 — 10-Finger Air Typing + Word Decoder:** Palm-anchored home-row calibration, palm-compensated finger strike detection, and probabilistic word decoding (2D spatial Gaussian + finger prior + `wordfreq`).

## Seed Configuration

A seed `config.example.toml` is provided with sane, safe defaults (including `output.mode = "preview"` so OS keystrokes are never injected unless you opt in). The app boots as-is; copy it to `config.local.toml` (gitignored) or pass `--config <path>` once you want custom tuning.

## Installation (`uv`)

Requires Python `>=3.10` and [`uv`](https://docs.astral.sh/uv/) (Python `3.12` is pinned in `.python-version` and locked in `uv.lock`). Heavy backends are exposed as optional extras so CI and lightweight consumers only install what they need (`dev` tools live in PEP 735 `[dependency-groups]` and install by default with `uv sync`):

```bash
# Development & architecture checks only (includes pytest and ruff)
uv sync

# Full desktop runtime (webcam + HUD + word decoder + OS input)
uv sync --extra all

# Headless CI / server runtime
uv sync --extra vision-headless --extra decoding
```

> **Note:** After syncing extras, pass `--no-sync` (or repeat `--extra ...`) with `uv run` so `uv` keeps your selected extras installed.

## Fast Local Verification

```bash
uv run --no-sync python scripts/validate_architecture.py --self-test
uv run --no-sync python scripts/validate_architecture.py
uv run --no-sync ruff check .
uv run --no-sync pytest -v
```

## Usage & Hotkeys

```bash
# Inspect environment, optional deps, model cache, and registered backends
uv run --no-sync virtual-keyboard doctor

# List discovered domain packages and metadata exports
uv run --no-sync virtual-keyboard domains --json

# Render a synthetic HUD preview PNG without a physical webcam
uv run --no-sync virtual-keyboard demo-render demo_hud.png

# Launch Phase 1 AR overlay mode in safe Preview-Only output (default)
uv run --extra all virtual-keyboard run

# Launch Phase 2 10-finger air-touch mode with probabilistic word decoding
uv run --extra all virtual-keyboard run --mode air_touch

# Opt into live OS keystroke injection (shows red LIVE OS INPUT badge)
uv run --extra all virtual-keyboard run --inject
```

| Hotkey | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `M` | Toggle mode (`ar_overlay` ↔ `air_touch`) |
| `T` | Toggle AR overlay trigger (`pinch` ↔ `dwell`) |
| `C` | Request home-row calibration (`air_touch` mode) |
| `1` / `2` / `3` | Pick decoded word candidate #1 / #2 / #3 (`air_touch` mode) |
| `I` | Toggle `PREVIEW` ↔ `LIVE OS INPUT` (preserves buffer) |
| `P` | Pause / resume key output |

## Domains

All bounded contexts live under `src/virtual_keyboard/<domain>/` with `api/`, `metadata.json`, and co-located `tests/`:

- `sensing` — Webcam, video replay, synthetic frames, IR/depth sensor base
- `hand_tracking` — MediaPipe Tasks `HandLandmarker` + One Euro smoothing
- `keyboard_layout` — Normalized QWERTY geometry & hit-testing
- `word_decoding` — Spatial Gaussian + `wordfreq` beam-search decoder
- `typing_engine` — Phase 1 AR overlay & Phase 2 10-finger air touch
- `key_output` — Preview buffer default & opt-in `pynput` OS injection

For plugging in Intel RealSense, grayscale/stereo IR cameras, or Ultraleap 3D hand trackers, see [`docs/ir_and_depth_sensors.md`](docs/ir_and_depth_sensors.md).

## OS Keystroke Injection Permissions (When Opting In)

By default, typed text renders only inside the HUD preview bar. When you later opt into OS-wide typing (`--inject` or hotkey `I`):

- **Windows:** Works out of the box for standard desktop windows (elevated/admin windows require running with matching privileges).
- **macOS:** Grant **Accessibility** permission to your terminal/Python app under *System Settings → Privacy & Security → Accessibility*.
- **Linux:** Works out of the box on **X11**. On **Wayland**, `pynput` cannot inject globally into all windows; use an X11 session or XWayland target window.

## License

MIT — see [`LICENSE`](LICENSE).
