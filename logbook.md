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
