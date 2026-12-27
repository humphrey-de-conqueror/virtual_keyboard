# logbook.md — Architecture Decisions & Lessons

> Tracks design decisions, dead-ends, and lessons learned per [Agentic-Friendly-Framework](https://github.com/humphrey-de-conqueror/Agentic-Friendly-Framework) §14.4.

## Session 1 — Feasibility, Doctrine Adoption & Milestone 0 Foundation (2026-12-25)

### Context & Decisions
- **Feasibility:** Confirmed mid-air virtual typing is feasible with a phased approach:
  - Phase 1 (AR overlay + pinch/dwell) works reliably on a standard RGB webcam today.
  - Phase 2 (10-finger mid-air touch typing) requires palm anchoring, palm-compensated strike isolation, and probabilistic word decoding (`2D Gaussian + finger prior + wordfreq`) to overcome missing tactile feedback and monocular depth noise.
- **Architecture source:** Adopted the repository owner's [`Agentic-Friendly-Framework`](https://github.com/humphrey-de-conqueror/Agentic-Friendly-Framework) doctrine:
  - Framework-aware domain root: `src/virtual_keyboard/<domain>/` (PEP 517 `src` layout, no repo-root `domains/`, no global `/tests/`).
  - Canonical shape inside each domain: `api/` (required), `metadata.json` (required), co-located `tests/`, optional `entities/` / `repositories/` / `infrastructure/` created only when needed (no empty scaffold dirs).
  - API-only cross-domain boundaries enforced in CI via pure-stdlib AST validator (`scripts/validate_architecture.py`).
  - Heavy backend libraries (`opencv-python`, `mediapipe`, `wordfreq`, `pynput`) isolated behind `pyproject.toml` optional extras (§4.4) and `infrastructure/` anti-corruption layers (§7).
  - Seed configuration (`config.example.toml`) ships sane defaults (§19).
- **Verified MediaPipe API constraint:** PyPI `mediapipe` (`1.5.0`) removed legacy `mp.solutions.hands`; Milestone 2 must use `mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.VIDEO` with monotonic timestamps, GPU→CPU delegate fallback, and cached `hand_landmarker.task` (~7.8 MB) under `~/.cache/virtual_keyboard/`.
- **Safety default:** App boots in `preview` mode so typing never hijacks active OS windows unless the user opts in via `--inject` or `I`.
- **Incremental delivery:** User requested incremental scheduled progress rather than building everything in one turn. Milestone 0 opens a Draft PR (`feat/virtual-keyboard-mvp`) and schedules a recurring 4-hour cloud trigger (`Asia/Kuala_Lumpur`) to execute Milestones 1–8 one milestone per run.

## Session 2 — Milestone 1 (`sensing` Domain) (2026-12-25)

### Delivered
- Created `src/virtual_keyboard/sensing/` with canonical shape (`metadata.json`, `api/`, `infrastructure/`, `tests/` — no `entities/` or `repositories/`, no empty scaffold dirs).
- Implemented `SensorCapabilities`, `SensorConfig`, `SensorFrame` (with shape/dtype/stream validation), `SensorBackend` protocol, `SensorError` / `SensorBackendUnavailableError`, and registry/factory helpers (`create_sensor`, `open_sensor`, `register_sensor_backend`, `list_sensor_backends`).
- Implemented `MonotonicTimestampClock`, `SyntheticSensor` (pure NumPy, optional IR/depth streams), `WebcamSensor` & `VideoFileSensor` (lazy `cv2` anti-corruption layer with injectable `cv2_module`), and `IRDepthSensorBase` (with `normalize_ir_to_uint8` and `depth_to_meters`).
- Added co-located unit and contract tests in `src/virtual_keyboard/sensing/tests/` (`15 passed`).

### Design Notes
- Preserved unflipped RGB output (`(H, W, 3)` `uint8`) across all adapters; `mirror_hud` travels strictly in `SensorFrame.metadata`.
- `SyntheticSensor.read()` raises `SensorError` if never opened and returns `None` after `close()` for clean shutdown loops.
- `cv2` remains lazily imported inside `infrastructure/opencv_sensors.py`, so `sensing` and its tests pass with only `numpy` + `dev` installed.
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`1 domain, 0 errors, 0 warnings, 0 boundary violations`), `ruff check .` PASS, `pytest src/virtual_keyboard/sensing/tests -v` PASS (`15 passed`).

## Session 3 — Milestone 2 (`hand_tracking` Domain) (2026-12-25)

### Delivered
- Created `src/virtual_keyboard/hand_tracking/` with canonical shape (`metadata.json`, `api/`, `entities/`, `infrastructure/`, `tests/` — no `repositories/`, no empty scaffold dirs).
- Implemented public contracts in `api/contracts.py` (21 landmark indices, `HAND_CONNECTIONS`, `Handedness`, `Finger`, `Point3D`, `HandObservation`, `TrackerConfig`, `FilterConfig`, `HandTracker`, `HandSmootherProtocol`, exceptions) depending strictly on `virtual_keyboard.sensing.api.SensorFrame`.
- Implemented `OneEuroFilter`, `OneEuroFilter3D`, and `HandSmoother` (per-hand 21-point filter banks for image + world landmarks with automatic reset after `> lost_reset_ms` or backward timestamps).
- Implemented `model_cache.py` (atomic download to `~/.cache/virtual_keyboard/hand_landmarker.task` with `VIRTUAL_KEYBOARD_CACHE_DIR` override and offline error hints), `MediaPipeHandTracker` (lazy `mediapipe` import, Tasks API `RunningMode.VIDEO` with namespace fallback, GPU→CPU delegate fallback, strictly monotonic timestamps, unflipped RGB `SRGB` wrapping), and `ReplayHandTracker`.
- Added co-located contract, filter/smoother, fake-SDK adapter, and optional real-SDK smoke tests (`test_mediapipe_real_sdk_smoke` gated via `pytest.importorskip("mediapipe")`).
- Updated `.github/workflows/ci.yml` to install `.[dev,vision-headless]` and run `pytest -v`.

### Lessons & Environment Notes
- Scheduled VM runs currently cannot resolve `pypi.org` DNS (`Temporary failure in name resolution`), while GitHub plugin egress (`gh`/`git`) works normally. This aligns with Agentic-Friendly-Framework §4.4 and §11.5–11.6: keep the local fast loop 100% offline with injected fake SDK adapters and run `.[dev,vision-headless]` real-SDK smoke tests in GitHub Actions CI.
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`2 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest src/virtual_keyboard/hand_tracking/tests src/virtual_keyboard/sensing/tests -v` PASS (`27 passed, 1 skipped`).

## Session 4 — Milestone 3 (`keyboard_layout` Domain) + CI MediaPipe Runtime Fix (2026-12-25)

### Delivered
- Created `src/virtual_keyboard/keyboard_layout/` as a dependency-free `embedded` leaf domain (`metadata.json`, `api/`, `entities/`, `tests/` — no `infrastructure/`, `repositories/`, or empty dirs).
- Implemented `KeyAction`, `ExpectedHand`, `ExpectedFinger`, `Rect`, `KeySpec`, `KeyHit`, `KeyboardLayout`, cached `get_qwerty_layout()` (44 non-overlapping keys across 5 staggered rows strictly inside `[0.0, 1.0] x [0.0, 1.0]`), `project_to_keyboard`, `project_to_frame`, `hit_test` (with sticky hover hysteresis margin), and `nearest_keys`.
- Added co-located contract and geometry unit tests in `src/virtual_keyboard/keyboard_layout/tests/` (`8 passed in 0.08s`).

### CI Diagnosis & Fix (§14.4)
- Milestone 2 GitHub Actions runs (`51752234896`, `51752229330`) passed validator, Ruff, and `pip install -e ".[dev,vision-headless]"`, failing only in `Run pytest suite` (raw blob log host unreachable from this VM). Source verification of MediaPipe `v1.5.0` confirmed `mp.tasks.BaseOptions`, `mp.tasks.vision.HandLandmarker`, `RunningMode.VIDEO`, `detect_for_video`, and `mp.Image(ImageFormat.SRGB, data=...)` match our adapter; documented Linux MediaPipe 1.x failures point to missing `libEGL.so.1` / `libGLESv2.so.2` / `libGL.so.1` / GLib libs on minimal Ubuntu runners.
- Added `sudo apt-get install -y --no-install-recommends libegl1 libgles2 libgl1 libglib2.0-0` to `.github/workflows/ci.yml` and added `--tb=short` to `pytest -v`.
- Note on aspect ratio for Milestone 7 (`word_decoding`): in normalized `[0, 1] x [0, 1]` keyboard coordinates, row height (`~0.183`) is >2x key width (`~0.084`), which is why `word_decoding` uses anisotropic Gaussian variances (`sigma_x = 0.055`, `sigma_y = 0.11`) as planned in `config.example.toml`.
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`3 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest src/virtual_keyboard/keyboard_layout/tests -v` PASS (`8 passed`).

## Session 5 — Milestone 4 (`typing_engine` Phase 1 — `AROverlayEngine`) (2026-12-25)

### CI Confirmation
- Milestone 3 GitHub Actions CI runs (`51782477584`, `51782470978`) both **succeeded** on Python 3.11 and 3.12, confirming the Linux MediaPipe runtime library fix (`libegl1 libgles2 libgl1 libglib2.0-0`) resolved the Milestone 2 failure cleanly.

### Delivered
- Created `src/virtual_keyboard/typing_engine/` as an `embedded` domain (`metadata.json`, `api/`, `entities/`, `tests/` — no `infrastructure/`, `repositories/`, or empty dirs), depending strictly on `hand_tracking.api` and `keyboard_layout.api`.
- Implemented append-only contracts in `api/contracts.py` (`TypingModeName`, `TriggerMode`, `KeyEventAction` incl. `REPLACE_WORD`, `KeyEvent`, `TouchSample`, `FingerCursorState`, `ModeVisualState`, `TypingConfig`, `TypingMode`, `TypingEngineError`) and registry/factory helpers in `api/factory.py`.
- Implemented `AROverlayEngine` in `entities/ar_overlay_engine.py`: unflipped→mirrored X projection (`mirror_hud`), two-hand independent pointers, scale-invariant pinch ratio (`thumb↔index / palm_scale`), hysteresis (`0.28 < 0.38`), debounce (`2` frames), empty-space slide-in guard, per-key cooldown (`220 ms`), dwell-to-press fallback with progress & no repeat-spam, one-shot `Shift`, and press-flash tracking.
- Added co-located contract and unit tests in `src/virtual_keyboard/typing_engine/tests/` (`11 passed in 1.09s`).
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`4 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest src/virtual_keyboard/typing_engine/tests -v` PASS (`11 passed`).

## Session 6 — Milestone 5 (`key_output` Domain) (2026-12-25)

### CI Confirmation
- Milestone 4 GitHub Actions CI runs (`51811490825`, `51811484294`) both **succeeded** on Python 3.11 and 3.12.

### Delivered
- Created `src/virtual_keyboard/key_output/` (`metadata.json`, `api/`, `entities/`, `infrastructure/`, `tests/` — no `repositories/`, no empty dirs), depending strictly on `typing_engine.api`.
- Implemented `OutputMode`, `OutputConfig`, `BufferSnapshot` (`is_live_os_input`), `OutputBackend` protocol, `KeyOutputError`, `OSInputUnavailableError`, and registry/factory helpers defaulting safely to `OutputMode.PREVIEW`.
- Implemented `TextBuffer` (`CHAR`, `SPACE`, `BACKSPACE`, `ENTER`, `CLEAR`, `REPLACE_WORD`, `current_word`, `max_chars` suffix cap), `PreviewOnlyAdapter`, and opt-in `PynputOSAdapter` (lazy `pynput` import, safe local-only `CLEAR`, pause control, and tailored per-OS hints for macOS Accessibility, Linux Wayland, headless X11, and Windows elevated windows).
- Added co-located contract, `TextBuffer`, and mocked adapter unit tests in `src/virtual_keyboard/key_output/tests/` (`8 passed in 0.21s`, zero host OS input calls).
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`5 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest src/virtual_keyboard/key_output/tests -v` PASS (`8 passed`).

## Session 7 — Milestone 6 (Playable Phase 1 MVP: `clients/hud` + `cli.py`) (2026-12-26)

### CI Confirmation
- Milestone 5 GitHub Actions CI runs (`51840606003`, `51840601499`) both **succeeded** on Python 3.11 and 3.12.

### Delivered
- Created unconstrained UI consumer `clients/hud/` (`png_io.py` pure-stdlib RGB PNG writer/validator, `renderer.py` translucent `HudRenderer` with OpenCV rounded-rect/label path + pure-NumPy fallback, `__init__.py`).
- Created composition root modules `src/virtual_keyboard/config.py` (TOML seed loader using stdlib `tomllib`), `app.py` (`VirtualKeyboardApp`, hotkeys `Q`/`ESC`/`T`/`I`/`P`/`C`/`M`, fail-safe preview revert on `OSInputUnavailableError`, deterministic `render_demo_frame`), `cli.py` (`run`, `demo-render`, `doctor`, `domains` with `--json`), and `__main__.py`.
- Added `pythonpath = ["."]` to `pyproject.toml` `[tool.pytest.ini_options]` and expanded `scripts/validate_architecture.py` `ADAPTER_FILES` to AST-check `cli.py`, `app.py`, and `config.py` alongside `clients/`.
- Added co-located tests in `clients/hud/tests/` (`test_hud_renderer.py`, `test_cli_contracts.py`; `7 passed, 1 skipped` locally — real OpenCV HUD smoke test runs in CI).
- Bug caught by end-to-end `demo-render` test: `_make_demo_hand` placed `MIDDLE_MCP` off-axis and `THUMB_TIP` with extra `dy=0.015`, inflating actual pinch ratio above `0.28`, and omitted a release frame between `H` and `I`; additionally `HandSmoother` lagged discrete 50 ms key jumps. Fixed geometry/release frame and disabled smoothing lag for the deterministic synthetic demo script — now types `"Hi"`, hovers `["F", "J"]`, and flashes `["SHIFT", "H", "I"]`.
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`5 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest clients/hud/tests -v` PASS (`7 passed, 1 skipped`), `virtual-keyboard demo-render /tmp/vk_demo_preview.png --json` PASS (`1280x720`, valid PNG, `73693` bytes).

## Session 8 — Milestone 7 (`word_decoding` Domain) (2026-12-26)

### CI Confirmation
- Milestone 6 GitHub Actions CI runs (`51868334781`, `51868340042`) both **succeeded** on Python 3.11 and 3.12.

### Delivered
- Created `src/virtual_keyboard/word_decoding/` as an `embedded` domain (`metadata.json`, `api/`, `entities/`, `infrastructure/`, `tests/` — no `repositories/`, no empty dirs), depending strictly on `keyboard_layout.api` to keep the dependency graph acyclic for Milestone 8.
- Implemented `api/contracts.py` (`WordDecodingError`, `LexiconBackendUnavailableError`, `LexiconEntry`, `TapObservation` with case-insensitive hand/finger coercion, `DecodedCandidate`, `DecoderConfig`, `LexiconProvider`, `WordDecoder`) and `api/factory.py` (`list_lexicon_backends`, `register_lexicon_backend`, cached `create_word_decoder` with `"auto"` fallback, `decode_taps`).
- Implemented `SpatialBeamWordDecoder` in `entities/beam_decoder.py`: prefix Trie with integer length bitmasks, anisotropic 2D Gaussian emissions (`sigma_x = 0.055`, `sigma_y = 0.11`), finger bonus / hand mismatch penalty, Zipf prior weighting, partial prefix completion via bounded best-first heap traversal, softmax probability normalization, and OOV raw fallback.
- Implemented `FallbackLexiconProvider` (zero-dep curated English lexicon) and lazy `WordfreqLexiconProvider` (injectable `wordfreq_module`, oversampling, ASCII lowercase alpha filter, Zipf sort before `[:max_words]` slice).
- Wired `[decoder]` into `src/virtual_keyboard/config.py`, added `lexicons` to `virtual-keyboard doctor` in `src/virtual_keyboard/cli.py`, updated `clients/hud/tests/test_cli_contracts.py` for 6 domains, and updated `.github/workflows/ci.yml` to install `.[dev,vision-headless,decoding]`.

### Calibration Notes & Fixes
- Default `prior_weight` tuned from `0.65` to `0.5`: on the normalized QWERTY layout, adjacent keys `H`/`J` sit `dx = 0.09114` apart (`spatial_pen = -1.3731` at `sigma_x = 0.055`). At `0.65`, the `"hello"` vs `"jello"` Zipf gap (`2.20`) produced `+1.4300`, overpowering a dead-center `"jello"` tap. At `0.5`, `+1.1000 < 1.3731`, so exact `"jello"` wins while an `"h"`/`"j"` midpoint tie still resolves to `"hello"`.
- Removed an early `len(dedup) >= max_words` break in `WordfreqLexiconProvider.load_words` so the oversampled list is sorted descending by `(zipf, word)` before slicing to `[:max_words]`.
- Verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest src/virtual_keyboard/word_decoding/tests clients/hud/tests -v` PASS (`20 passed, 2 skipped`), `virtual-keyboard domains --json` and `doctor --json` PASS.

## Session 9 — Milestone 8 (`typing_engine` Phase 2 `AirTouchEngine` & Final Polish) (2026-12-26)

### CI Confirmation
- Milestone 7 GitHub Actions CI runs (`51894488410`, `51894492481`) both **succeeded** on Python 3.11 and 3.12 (including the real `wordfreq` top-30k smoke test).

### Delivered
- Bumped `src/virtual_keyboard/typing_engine/metadata.json` to `0.2.0`, adding `word_decoding` dependency (`DecoderConfig`, `TapObservation`, `WordDecoder`, `create_word_decoder`) and expanded `hand_tracking` / `keyboard_layout` symbol declarations.
- Extended `typing_engine/api/contracts.py` append-only with `AirTouchConfig`, `TypingConfig.air_touch` / `TypingConfig.decoder` defaults, and `TypingMode.select_candidate(index, timestamp_ms=0)`.
- Implemented `HomeRowCalibrator` (`entities/calibration.py`), `TenFingerStrikeDetector` (`entities/strike_detector.py` — palm velocity subtraction, 3D PIP flexion delta impulse, refractory lockout, sympathetic finger winner-take-all), and `AirTouchEngine` (`entities/air_touch_engine.py` — registered as `"air_touch"` in `api/factory.py`).
- Wired `[air_touch]` TOML parsing into `config.py`, candidate selection hotkeys (`1`/`2`/`3`) + `M` mode-toggle config preservation into `app.py`, and Phase 2 calibration status, highlighted top-1 candidate border, and updated hotkey legend into `clients/hud/renderer.py`.
- Added `docs/ir_and_depth_sensors.md` extension guide covering Intel RealSense (`IRDepthSensorBase`), grayscale/stereo IR cameras, and native 3D hand trackers (Ultraleap); polished `README.md`, `AGENTS.md`, and `BACKLOG.md` (all Milestones 0–8 `[DONE]`).

### Bugs Caught & Verification
- Fixed `compute_pip_flexion_deg` checking `hand.landmarks_world is not None` instead of truthiness (`landmarks_world` defaults to empty tuple `()`).
- Updated synthetic hover-approach geometry in `test_intentional_finger_strike_and_refractory_window` so the fingertip lands inside key `F` rather than pushing down into row `C`.
- Full verification: `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `pytest -v` PASS (`79 passed, 3 skipped` offline — real `mediapipe`, `cv2`, and `wordfreq` smoke tests run in GitHub Actions CI), `virtual-keyboard demo-render /tmp/vk_demo_final.png --json` PASS (`1280x720`, `73693` bytes).

## Session 10 — Migrate Python Project Management to `uv` (2026-12-26)

### Delivered
- Added `.python-version` (`3.12`) and updated `pyproject.toml`: moved `dev` (`pytest`, `ruff`) to PEP 735 `[dependency-groups]` so `uv sync` installs dev tools by default, and declared `[tool.uv] conflicts` between `vision`/`all` (`opencv-python`) and `vision-headless` (`opencv-python-headless`).
- Generated cross-platform `uv.lock` (`63` packages resolved) and synced `.venv` via `uv sync --frozen --extra vision-headless --extra decoding`.
- Updated `.github/workflows/ci.yml` to use `astral-sh/setup-uv@v10.4.2` (`enable-cache: true`), `uv sync --frozen --extra vision-headless --extra decoding`, and `uv run --no-sync` across validator, Ruff, and pytest steps.
- Updated missing-dependency error hints and test regexes across `sensing`, `hand_tracking`, `word_decoding`, and `key_output` from `pip install -e` to `uv sync --extra ...`.
- Updated `README.md` and `AGENTS.md` to standardize on `uv sync` and `uv run --no-sync` / `uv run --extra all`.

### Verification
- `uv lock --check` PASS, `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `uv run --no-sync pytest -v` PASS (**`82 passed in 10.47s`, 0 skipped** — including real MediaPipe `1.5.0`, OpenCV headless, and `wordfreq` `3.1.1` smoke tests), `doctor --json` (`cv2: true, mediapipe: true, wordfreq: true`), `demo-render /tmp/vk_demo_uv.png --json` (`renderer_backend: "opencv"`, `131553` bytes).

## Session 11 — Linux V4L2 Camera Discovery, Auto-Fallback & CLI Fixes (2026-12-27)

### Problem
- First local Linux desktop test reported `ioctl(VIDIOC_G_INPUT): Inappropriate ioctl for device` / `Failed to open webcam at camera_index=0`. On Linux V4L2, `/dev/video0` is often a metadata, loopback, or codec node rather than the real capture stream (which frequently lives at `/dev/video1` or `/dev/video2`).

### Delivered
- Bumped `src/virtual_keyboard/sensing/metadata.json` to `0.2.0` and exported `discover_cameras` query.
- Added `CameraDeviceInfo` DTO and append-only `SensorConfig.auto_fallback_camera: bool = True` in `sensing/api/contracts.py`.
- Added pure-stdlib `sensing/infrastructure/camera_discovery.py` inspecting `/dev/video*`, `/sys/class/video4linux/videoN/name`, read/write permissions, and V4L2 `VIDIOC_QUERYCAP` capture flags (no OpenCV probing noise or LED wakeups; non-Linux safe).
- Updated `WebcamSensor` to auto-fallback to the first readable capture node when default `camera_index` fails (respecting `auto_fallback_camera=False` when `--camera` is explicit), emit the active `camera_index` in `SensorFrame.metadata`, and format actionable error diagnostics (detected nodes, Linux `video` group permission hint, `--camera` / `--video` / `demo-render` guidance).
- Updated `cli.py`: `doctor` reports `cameras` (text & JSON), `run --video <path>` auto-selects `backend="video"` when `--backend` is omitted, and `run --camera <idx>` disables auto-fallback so explicit selection stays strict.
- Added unit and CLI contract tests in `test_sensing_adapters.py` and `test_cli_contracts.py`.

### Verification
- `uv lock --check` PASS, `validate_architecture.py --self-test` PASS, `validate_architecture.py` PASS (`6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`), `ruff check .` PASS, `uv run --no-sync pytest -v` PASS (**`85 passed in 11.33s`, 0 skipped**), `virtual-keyboard doctor --json` PASS (`"cameras": []` cleanly in headless VM).




