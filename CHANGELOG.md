# Changelog

All notable changes to open-ai-hci. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [semantic versioning](https://semver.org/) (while below 1.0, a minor version may change behaviour; each such
change is listed under **Changed**).

## [Unreleased]

### Added
- **Air drawing demo** (`integrations/web/air-draw.html`): draw in the browser by pinching, with undo, colours, pen size and PNG export. Needs no install beyond the WebSocket bridge, and also works with a mouse.

### Changed
- The README is now a short landing page; the detailed guides moved to `docs/`.

## [0.4.0]

### Added
- **Plugin system.** Third-party packages register sensors, processors and actions under the entry-point groups
  `open_ai_hci.sensors`, `open_ai_hci.processors` and `open_ai_hci.actions`. Nothing installed is loaded automatically:
  enable a plugin by name with `plugins.load` in the config, `--plugin NAME`, or `engine.add_plugin("name", **options)`.
  `open-ai-hci plugins` lists what is installed; `doctor` mentions it too.
- **WebSocket bridge security.** `websocket.token` (or `OPEN_AI_HCI_WS_TOKEN`, or `--ws-token`) makes every client prove it
  knows a shared secret, by `?token=` in the URL or an `auth` first message; clients that do not are closed with code 1008 and
  receive nothing. `websocket.allowed_origins` rejects browser pages from other origins with HTTP 403. The JavaScript client
  has a `token` option and the Unity receiver an `accessToken` field.
- **Audit log.** `audit.enabled` / `--audit FILE` / `AuditLog` write a JSON-lines record of what was performed (clicks, voice /
  LLM intents, bound hotkeys, pause / resume, profile switches, bridge client connects and failed logins). Cursor movement and
  landmarks are never logged. Rotates past `audit.max_mb`.
- **Dwell click** (accessibility): hold the cursor still and it clicks (`dwell.*`, `--dwell`, GUI check box and slider). Emits
  `dwell_progress`, `dwell_click`, `dwell_cancel`. Never fires while paused, pinching or when the hand is lost.
- **`open-ai-hci selftest`**: an end-to-end check that needs no camera (synthetic hand through the real pipeline, dwell, audit,
  WebSocket token, plugins). `--hardware` additionally opens the real camera, loads the real MediaPipe models and reports
  per-frame latency.
- GUI: Dwell click and Audit log check boxes, a dwell-time slider and a bridge access-token field.
- **Windows executable.** `open-ai-hci-vX.Y.Z-windows-x64.exe` (PyInstaller, one file, no Python needed): double-click for the
  control panel, or run it from a terminal for the command line. Built and smoke-tested on Windows by CI. It leaves out the
  offline LLM, voice, the Train button and pip-installed plugins, and it is not code-signed (SmartScreen may warn).
  Build it yourself with the command in `docs/windows-exe.md`.
- Release automation: `.github/workflows/release.yml` builds the wheel, sdist and exe, creates the GitHub release with notes
  taken from this file, and (opt-in, repository variable `PUBLISH_TO_PYPI=true`) publishes to PyPI with trusted publishing,
  when a `v*` tag is pushed.
- The test suite blocks real internet access and has per-test timeouts; CI also runs `selftest` on Linux, Windows and macOS.

### Changed
- `WebSocketBridge` and the config validation **refuse to listen on a non-loopback address without a token**. Loopback behaviour
  is unchanged (no token needed).
- The default pipeline now always contains the (inert unless `dwell.enabled`) `DwellClickProcessor`, so the GUI can switch dwell
  click on without a restart. `engine.processors` therefore lists `dwell` after `gesture_rules`.
- New mouse option `click_on_dwell` (default on) controls whether `OSMouseAction` reacts to `dwell_click`.

## [0.3.0]

### Added
- Built-in offline micro-LLM (llama.cpp, extra `[local-llm]`) as the default LLM provider, with GUI download / load / test.
- Per-app gesture profiles that follow the active window.
- Two-hand gestures: pinch-zoom (Ctrl + wheel), two-fist pause, per-hand pinch events.
- `ObjectSensor` and `PoseSensor`; Live Camera View in the GUI; optional cursor screenshot for vision models.
- Unity and browser integrations; WebSocket toggle and port in the GUI.
- Linux / Windows / macOS CI matrix.

### Fixed
- Windows `wheel_unit` test.

## [0.2.0]

### Added
- Desktop control panel (`open-ai-hci gui`), ONNX gesture trainer (`record`, `train`), LLM intent router, voice and VLM plugins,
  calibration profiles, the open-palm pause gesture.

### Changed
- Head-flick right click is off by default (it fired by accident); right click is a thumb + middle-finger pinch. The
  `prototype` profile restores v0.1 behaviour.

## [0.1.0]

- Initial release: Sensors -> Processors -> Actions pipeline with a typed event bus, hand and face sensors, smoothing
  filters, deterministic gesture rules, OS mouse / keyboard actions and the WebSocket bridge.
