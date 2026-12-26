# BACKLOG.md — `virtual_keyboard`

> Single planning source of truth per [Agentic-Friendly-Framework](https://github.com/humphrey-de-conqueror/Agentic-Friendly-Framework) §20.

## Hard Goals

- **Pluggable sensing & tracking:** Clean `SensorBackend` and `HandTracker` protocols so a standard RGB webcam works today and IR / depth / Ultraleap hardware can drop in later without changing typing engines.
- **Phase 1 reliable AR overlay typing:** Mirrored two-hand index hover over a translucent QWERTY HUD with scale-invariant pinch-to-press (hysteresis, debounce, cooldown) and optional dwell-to-press fallback.
- **Phase 2 10-finger air typing:** Palm-anchored home-row calibration, palm-compensated downward velocity + PIP flexion strike detection, and a probabilistic word decoder (`2D Gaussian + finger prior + wordfreq`).
- **Safe output defaults:** Preview-Only buffer by default; OS-wide keystroke injection (`pynput`) strictly opt-in (`--inject` / `I`).
- **Architecture compliance:** 0 validator errors, 0 cross-domain internal imports, and co-located unit + contract tests for every domain (`scripts/validate_architecture.py`).

## Soft Goals

- Smooth 30+ FPS CPU execution on typical laptop webcams.
- Low-latency One Euro smoothing with automatic reset after hand loss (`>300 ms`).
- Headless `--demo-render` preview image generation without a physical webcam.
- Clear cross-platform OS injection permission guidance (Windows, macOS Accessibility, Linux X11 vs Wayland).

## Domain Map

| Domain | Goals Owned |
|---|---|
| `sensing` | Pluggable webcam, video replay, synthetic frame generator, and IR/depth sensor base |
| `hand_tracking` | MediaPipe Tasks `HandLandmarker` wrapper, One Euro smoothing, direct 3D tracker interface |
| `keyboard_layout` | Normalized QWERTY geometry, hit-testing with hover hysteresis, finger-to-key map |
| `word_decoding` | Spatial Gaussian + finger-column prior + `wordfreq` beam-search decoder |
| `typing_engine` | Phase 1 AR overlay (pinch/dwell) & Phase 2 10-finger palm-anchored air touch |
| `key_output` | `TextBuffer` state machine, Preview-Only default, opt-in `pynput` OS injection |
| `clients/hud` + `cli.py` | Translucent OpenCV HUD consumer & single CLI entrypoint |

## Ordered Milestone Queue

### [DONE] Milestone 0 — Repository Foundation & Automation
- **Owner:** repo root / `scripts/` / `.github/`
- **Deliverables:** `.gitignore`, `pyproject.toml` (PEP 517 `src` layout + optional extras), `src/virtual_keyboard/__init__.py`, `config.example.toml` seed config, `scripts/validate_architecture.py` (metadata + shape + AST import boundary validator with `--self-test`), `AGENTS.md`, `BACKLOG.md`, `logbook.md`, `README.md`, `.github/workflows/ci.yml`, Draft PR on `feat/virtual-keyboard-mvp`, and recurring 4-hour cloud scheduled task.
- **Passing criteria:** `--self-test` passes, validator reports 0 errors / 0 violations, `ruff check .` passes, `import virtual_keyboard` prints `0.1.0`.

### [DONE] Milestone 1 — `sensing` Domain
- **Owner:** `src/virtual_keyboard/sensing/`
- **Deliverables:** `api/` (`SensorCapabilities`, `SensorConfig`, `SensorFrame`, `SensorBackend` protocol, `SensorError`, `SensorBackendUnavailableError`, `create_sensor`, `open_sensor`, `register_sensor_backend`, `list_sensor_backends`, `IRDepthSensorBase`), `infrastructure/` (`MonotonicTimestampClock`, `SyntheticSensor`, `WebcamSensor`, `VideoFileSensor`, `IRDepthSensorBase`), `metadata.json`, co-located `tests/` (unit + contract tests).
- **Passing criteria:** `validate_architecture.py` 0 errors/0 warnings/0 violations; `ruff check .` clean; `pytest src/virtual_keyboard/sensing/tests -v` 15 passed without hardware or `opencv-python` installed; `metadata.json` exports verified against `api/`.

### [DONE] Milestone 2 — `hand_tracking` Domain
- **Owner:** `src/virtual_keyboard/hand_tracking/`
- **Deliverables:** `api/` (`Point3D`, `Handedness`, `Finger`, landmark constants & `HAND_CONNECTIONS`, `HandObservation`, `TrackerConfig`, `FilterConfig`, `HandTracker` & `HandSmootherProtocol`, `create_hand_tracker`, `create_hand_smoother`, `register_hand_tracker`, `list_hand_trackers`, `ensure_hand_landmarker_model`), `entities/` (`OneEuroFilter` 1D/3D, `HandSmoother` with `>300 ms` loss reset), `infrastructure/` (`model_cache`, `MediaPipeHandTracker` using `mediapipe>=1.0` Tasks API `RunningMode.VIDEO` with monotonic timestamps and GPU→CPU fallback, `ReplayHandTracker`), `metadata.json`, co-located `tests/`. Updated `.github/workflows/ci.yml` to install `.[dev,vision-headless]` and run `pytest -v`.
- **Passing criteria:** Validator `2 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; `pytest` `27 passed, 1 skipped` locally (real MediaPipe smoke test skipped offline because PyPI DNS is blocked in scheduled runs, executed in GitHub Actions CI).

### [DONE] Milestone 3 — `keyboard_layout` Domain
- **Owner:** `src/virtual_keyboard/keyboard_layout/`
- **Deliverables:** `api/` (`KeyAction`, `ExpectedHand`, `ExpectedFinger`, `Rect`, `KeySpec`, `KeyHit`, `KeyboardLayout`, `get_qwerty_layout`, `hit_test`, `nearest_keys`, `project_to_keyboard`, `project_to_frame`), `entities/` (`DEFAULT_HUD_RECT`, `build_qwerty_layout` 44-key normalized QWERTY, geometry queries), `metadata.json` (`deployment.mode: "embedded"`), co-located `tests/`. Also added `libegl1 libgles2 libgl1 libglib2.0-0` to `.github/workflows/ci.yml` to fix MediaPipe Linux headless runtime libs from Milestone 2 CI.
- **Passing criteria:** Validator `3 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; `pytest src/virtual_keyboard/keyboard_layout/tests -v` 8 passed (bounds, zero overlap, round-trip projection, sticky hysteresis, finger mapping, nearest keys, contract exports).

### [DONE] Milestone 4 — `typing_engine` Phase 1 (`AROverlayEngine`)
- **Owner:** `src/virtual_keyboard/typing_engine/`
- **Deliverables:** `api/` (`TypingModeName`, `TriggerMode`, `KeyEventAction`, `KeyEvent`, `TouchSample`, `FingerCursorState`, `ModeVisualState`, `TypingConfig`, `TypingMode` protocol, `TypingEngineError`, `create_typing_engine`, `register_typing_mode`, `list_typing_modes`), `entities/` (`AROverlayEngine` with unflipped→mirrored `x` projection, two-hand index hover, scale-invariant pinch ratio with hysteresis/debounce/cooldown, empty-space slide-in guard, dwell-to-press fallback, one-shot `Shift`, press flash), `metadata.json` (`deployment.mode: "embedded"`), co-located `tests/`.
- **Passing criteria:** Validator `4 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; `pytest src/virtual_keyboard/typing_engine/tests -v` 11 passed.

### [DONE] Milestone 5 — `key_output` Domain
- **Owner:** `src/virtual_keyboard/key_output/`
- **Deliverables:** `api/` (`OutputMode`, `OutputConfig`, `BufferSnapshot`, `OutputBackend` protocol, `KeyOutputError`, `OSInputUnavailableError`, `create_output_backend`, `register_output_backend`, `list_output_backends`), `entities/` (`TextBuffer` handling chars, space, backspace, enter, clear, `REPLACE_WORD`, `current_word`, `max_chars` cap), `infrastructure/` (`PreviewOnlyAdapter` default, opt-in `PynputOSAdapter` with lazy `pynput` import, safe local-only `CLEAR`, pause control, and per-OS permission hints), `metadata.json`, co-located `tests/`.
- **Passing criteria:** Validator `5 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; `pytest src/virtual_keyboard/key_output/tests -v` 8 passed with zero host OS side effects.

### [DONE] Milestone 6 — Playable Phase 1 MVP (`clients/hud` + `cli.py`)
- **Owner:** `clients/hud/` + `src/virtual_keyboard/cli.py` + `app.py` + `config.py`
- **Deliverables:** Translucent `HudRenderer` (`clients/hud/renderer.py`, OpenCV rounded-rect/label path + pure-NumPy fallback + pure-stdlib `png_io.py`), `config.py` seed TOML loader, `app.py` orchestration loop & hotkey controller (`Q`/`ESC`, `T`, `I`, `P`, `C`, `M`) + `render_demo_frame`, `cli.py` single entrypoint (`run`, `demo-render`, `doctor`, `domains` with `--json`), `__main__.py`, expanded validator `ADAPTER_FILES`, and `clients/hud/tests/`.
- **Passing criteria:** Validator `5 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)` (checking `clients`, `cli.py`, `app.py`, `config.py`); `ruff check .` clean; `pytest clients/hud/tests -v` `7 passed, 1 skipped`; `virtual-keyboard demo-render` writes valid 1280×720 PNG (`typed_text="Hi"`, `hovered=["F", "J"]`, `pressed=["SHIFT", "H", "I"]`); `domains --json` reports all 5 built domains.

### [DONE] Milestone 7 — `word_decoding` Domain
- **Owner:** `src/virtual_keyboard/word_decoding/` + `config.py` + `cli.py` + `.github/workflows/ci.yml`
- **Deliverables:** `metadata.json` (`deployment.mode: "embedded"`, acyclic `dependencies: {"keyboard_layout": [...]}`), `api/` (`LexiconEntry`, `TapObservation` with case-insensitive hand/finger coercion, `DecodedCandidate`, `DecoderConfig`, `LexiconProvider`, `WordDecoder`, `WordDecodingError`, `LexiconBackendUnavailableError`, `create_word_decoder`, `decode_taps`, `list_lexicon_backends`, `register_lexicon_backend`), `entities/beam_decoder.py` (`SpatialBeamWordDecoder` with prefix Trie + length bitmasks, anisotropic 2D Gaussian emissions, hand/finger priors, partial completion, and raw fallback), `infrastructure/` (`FallbackLexiconProvider`, lazy `WordfreqLexiconProvider` sorting before slicing), co-located `tests/` (including `pytest.importorskip("wordfreq")` smoke test), `[decoder]` wired into `config.py` / `cli.py doctor`, and CI updated to install `.[dev,vision-headless,decoding]`.
- **Passing criteria:** Validator `6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; `pytest src/virtual_keyboard/word_decoding/tests clients/hud/tests -v` `20 passed, 2 skipped` offline (clean/noisy/slip/prior/trade-off/partial/fallback verified; real `wordfreq` smoke test executes in GitHub Actions CI).

### [DONE] Milestone 8 — `typing_engine` Phase 2 (`AirTouchEngine`) & Final Polish
- **Owner:** `src/virtual_keyboard/typing_engine/` + `clients/hud/` + `docs/`
- **Deliverables:** Bumped `typing_engine/metadata.json` to `0.2.0` adding `word_decoding.api` dependency; extended `contracts.py` (`AirTouchConfig`, `TypingConfig` append-only fields, `TypingMode.select_candidate`); implemented `HomeRowCalibrator` (`calibration.py`), `TenFingerStrikeDetector` (`strike_detector.py`), and `AirTouchEngine` (`air_touch_engine.py`, registered as `"air_touch"`); wired `[air_touch]` config, `1`/`2`/`3` candidate hotkeys, `M` mode-toggle preservation, and Phase 2 HUD calibration/candidate/footer polish; added `docs/ir_and_depth_sensors.md` extension guide; refreshed `README.md`, `AGENTS.md`, `logbook.md`.
- **Passing criteria:** Validator `6 domain(s), 0 error(s), 0 warning(s), 0 boundary violation(s)`; `ruff check .` clean; full `pytest -v` `79 passed, 3 skipped` offline (whole-hand downward motion triggers 0 false strikes, intentional finger taps fire with refractory lockout, noisy `"h-d-l-l-o"` commits `"hello "` on `Space`, mid-word `"keyb"` selects `"keyboard "`, `virtual-keyboard demo-render` valid 1280×720 PNG).
