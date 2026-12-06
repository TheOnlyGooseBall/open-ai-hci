# open-ai-hci

**Turn any webcam into a programmable input device.** `open-ai-hci` is a modular Python framework for real-time Human-Computer Interaction: hand and face gestures in, mouse / keyboard / WebSocket events out, with a typed event bus in the middle.

> **Fast by default, AI by choice.** The core runs on deterministic computer vision only (OpenCV + MediaPipe + geometry), with no neural runtime to install and nothing that adds latency. Custom ONNX gesture classifiers, voice commands and VLM agents are optional plugins (`open-ai-hci[ai]`) that never load unless you ask for them.

```python
from open_ai_hci import HCIEngine

hci = HCIEngine()
hci.on("pinch_start", lambda event: print("Pinched!", event))
hci.run(show_hud=True)
```

That is a working touchless mouse: your index finger moves the cursor, a thumb-index pinch clicks and drags, a sharp head flick right-clicks.

## Use cases

Desktop apps and games (camera input without writing vision code), accessibility tools (hands-free pointing with tunable thresholds), robotics and installations (stream landmarks over WebSocket), spatial UIs (Unity / Unreal / Godot / web clients), and research (record labelled landmarks, train your own classifier, drop it back in).

---

## Install

```bash
git clone https://github.com/TheOnlyGooseBall/open-ai-hci
cd open-ai-hci
pip install -e .              # lightweight core: numpy, opencv-python, mediapipe, pyautogui
pip install -e ".[ai]"        # + onnxruntime, websockets  (custom gesture models, WebSocket bridge)
pip install -e ".[voice]"     # + faster-whisper, sounddevice  (voice commands)
pip install -e ".[all]"       # everything optional
```

Check your setup at any time:

```bash
python -m open_ai_hci doctor
```

Requires Python 3.10+, a webcam, and (for OS mouse control) a desktop session. See [Troubleshooting](#troubleshooting) for macOS permissions and Linux/Wayland notes.

## Try it

```bash
python -m open_ai_hci                    # the prototype behaviour with the diagnostic HUD
python -m open_ai_hci --profile precise  # One-Euro smoothing, every frame processed
python -m open_ai_hci --no-mouse         # tracking + HUD only; your cursor is untouched
python examples/01_mouse_hud_demo.py
```

Press **q** in the preview window to quit. **Safety:** PyAutoGUI's failsafe is on: throw the *physical* mouse into any screen corner to stop immediately (any held button is released).

---

## How it works

```
 Camera ──► frame (mirrored, BGR + RGB)
              │
   ┌──────────▼───────────┐   HandSensor · FaceSensor · PoseSensor · your sensor
   │       SENSORS        │   → fill ctx.hands / ctx.faces / ctx.poses / ctx.extras
   └──────────┬───────────┘
   ┌──────────▼───────────┐   SmoothingProcessor        (EMA / One-Euro / Kalman cursor)
   │      PROCESSORS      │   GestureRulesProcessor     (pinch, drag, head flick, scroll, blink)
   │  decide what it MEANS│   ONNXGestureClassifier  ┐  optional AI plugins,
   └──────────┬───────────┘   MultimodalAgent        ┘  loaded only if you add them
              │  emits typed events
   ┌──────────▼───────────┐
   │      EVENT  BUS      │◄── hci.on("pinch_start", fn)   hci.on("*", fn)   hci.emit(...)
   └──────────┬───────────┘
   ┌──────────▼───────────┐   OSMouseAction · OSKeyboardAction · WebSocketBridge
   │       ACTIONS        │   your action (print, robot, game, MQTT, ...)
   └──────────────────────┘
              HUD (optional) draws diagnostics on the frame and shows the window
```

Everything is a small class with a three-method lifecycle (`attach` → `setup` → `close`) and one job. The engine owns the loop, the FPS counter and error isolation: a plugin that raises is logged and reported as an `error` event, and the loop keeps running.

### Default behaviour (identical to the original prototype)

| Behaviour | Default | Config key |
|---|---|---|
| Capture | 1280×720, mirrored | `camera.width/height/mirror` |
| Frame skipping | process every 2nd frame | `camera.frame_skip` |
| Hands | 1 hand, detection/tracking confidence 0.70 | `hand.*` |
| Cursor | index fingertip (landmark 8), EMA smoothing **0.20** | `smoothing.kind/alpha` |
| Left click / drag | thumb tip (4) to index tip (8) distance **< 45 px** = button held | `hand.pinch_threshold_px` |
| Right click | nose tip (landmark 1) moves **> 28 px** horizontally and `> 3×` its vertical move, then a **1.2 s** cooldown | `face.flick_*` |
| Hand lost | held button is released, cursor stays put | |
| HUD | dark info box, colour-coded pinch state (green = holding, orange = open, red = no hand), fingertip / thumb / nose markers, 1 s action banner | `hud.*` |
| Failsafe | PyAutoGUI corner failsafe on | `mouse.failsafe` |

These defaults are pinned by a test that replays 600 random frames through both the framework and a verbatim copy of the prototype's logic and asserts identical mouse and click decisions.

**Deliberate differences from the single-file prototype** (all configurable, none change the thresholds):

- The first cursor sample is used as-is instead of gliding in from the top-left corner (the prototype's EMA started at `(0, 0)`).
- Cursor targets are kept 2 px inside the screen (`OSMouseAction(clamp_margin=...)`) so a hand at the edge of the camera view cannot trip the failsafe by accident.
- Pixel thresholds scale with the capture width relative to 1280 (factor 1.0 at 1280 px), so a camera that refuses 1280×720 behaves consistently.
- A clear error replaces the silent failure when the camera cannot be opened.
- Additions: `pinch_end` / `drag_*` / `head_flick_left|right` events and everything under [AI plugins](#ai-plugins-optional).

---

## Events

Subscribe with `hci.on(name, handler)`, as a decorator (`@hci.on("pinch_start")`), with `hci.once(...)`, or to everything with `hci.on("*", handler)` (the per-frame `frame` event is excluded from `"*"`). Payload keys are readable as attributes: `event.x`, `event.get("x")` or `event.data["x"]`. Misspelled built-in names (`"pinch_strat"`) trigger a warning that suggests the right one.

| Event | Payload | Fired when |
|---|---|---|
| `hand_detected` / `hand_lost` | `count` | first hand appears / last disappears |
| `face_detected` / `face_lost` | `count` | same for faces |
| `pose_detected` / `pose_lost` | `count` | same for full-body pose (opt-in sensor) |
| `cursor_move` | `x, y, raw_x, raw_y` | every processed frame with a hand (smoothed + raw screen px) |
| `pinch_start` | `x, y, distance, handedness` | thumb-index distance drops below the threshold |
| `pinch_end` | `reason ("released"/"hand_lost"), x, y` | pinch released |
| `drag_start` / `drag_move` / `drag_end` | `x, y, start_x, start_y` / `x, y, dx, dy` / `reason, x, y` | cursor travels `hand.drag_threshold_px` while pinched |
| `head_flick`, `head_flick_left`, `head_flick_right` | `direction, dx, dy, x, y` | sharp horizontal nose flick |
| `blink` | `ear` | a blink (`face.enable_blink = True`) |
| `scroll_start` / `scroll` / `scroll_end` | `amount` (wheel clicks, + is up) | two-finger scroll pose (`hand.scroll_enabled = True`) |
| `gesture`, `gesture_<label>`, `gesture_end` | `gesture, confidence, previous, handedness` | ONNX classifier |
| `voice_command` / `intent` / `vlm_result` | see [multimodal agent](#voice-vlm-and-intent-fusion) | voice / VLM plugins |
| `alert` | `text` | anything worth showing in the HUD banner |
| `frame` | `ctx, fps` | every processed frame (subscribe by name) |
| `key_press` | `key, char` | key pressed in the HUD window |
| `engine_start` / `engine_stop` / `error` | – / – / `component, message, count` | lifecycle and plugin failures |

Event objects also carry `name`, `timestamp`, `frame_index` and `source`. Payload keys with those names are rejected at emit time, because they would be shadowed.

```python
@hci.on("drag_move")
def on_drag(event):
    canvas.move_to(event.x, event.y)

hci.on("head_flick_left", lambda e: print("back"))
hci.once("hand_detected", lambda e: print("hello"))

hci.bus.register_event("my_event")          # declare custom events (silences the typo check)
hci.emit("my_event", answer=42)
```

## Configuration

```python
from open_ai_hci import HCIConfig, HCIEngine

cfg = HCIConfig()                          # prototype defaults
cfg = HCIConfig.from_profile("precise")    # "default" | "precise" | "fast" | "accessibility"
cfg.hand.pinch_threshold_px = 55
cfg.smoothing.kind = "one_euro"            # "ema" | "one_euro" | "kalman" | "none"
cfg.smoothing.screen_margin = 0.1          # reach the screen corners without stretching your arm
cfg.camera.source = "recording.mp4"        # camera index, video file, or stream URL

cfg.save("my_profile.json")                # .yaml / .yml works too (pip install pyyaml)
hci = HCIEngine(HCIConfig.load("my_profile.json"))     # or: HCIEngine("accessibility")
```

Invalid values are rejected with a readable list of every problem (`cfg.validate()` runs automatically on load). All options are plain dataclasses under `open_ai_hci/config.py`.

**Profiles:** `precise` = One-Euro smoothing + every frame + pinch hysteresis; `fast` = 640×480, lighter smoothing; `accessibility` = steadier cursor, easier pinch (60 px), gentler flick (20 px, 1.5 s).

### Smoothing

| `smoothing.kind` | Character |
|---|---|
| `ema` (default) | the prototype's exponential average, `y += (x − y) · alpha` |
| `one_euro` | adaptive: steady when you hold still, low-lag when you move fast. Tune `one_euro_min_cutoff` (lower = steadier) and `one_euro_beta` (higher = less lag in fast motion) |
| `kalman` | constant-velocity Kalman filter: best jitter rejection, a little lag |
| `none` | raw |

## Compose your own pipeline

```python
from open_ai_hci import (HCIEngine, HCIConfig, MouseConfig, HandSensor, OSKeyboardAction,
                         WebSocketBridge, ONNXGestureClassifier)

hci = HCIEngine(HCIConfig(mouse=MouseConfig(enabled=False)))    # events only, cursor untouched

hci.add_action(OSKeyboardAction({
    "head_flick_left":  "alt+left",                              # hotkey
    "head_flick_right": "alt+right",
    "blink":            [("hotkey", "ctrl", "a"), ("press", "delete")],   # macro
    "pinch_start":      lambda e: my_app.select(e.x, e.y),       # or any Python callable
}, cooldown_s=1.0))
hci.add_action(WebSocketBridge(port=8765, stream_landmarks=True))
hci.add_processor(ONNXGestureClassifier("fist_open_peace.onnx"))

hci.run()
```

Pass `sensors=`, `processors=` or `actions=` to the constructor to replace a whole layer, and use `hci.remove(OSMouseAction)` / `hci.get(HandSensor)` to adjust the defaults. To feed your own frames (a game, a screen grabber) skip the camera loop:

```python
with HCIEngine() as hci:
    ctx = hci.process_frame(bgr_frame)     # runs sensors → processors → actions, returns the FrameContext
    print(ctx.hand.index_tip, ctx.pinch_status)
```

`hci.start()` runs the loop on a background thread (keep the HUD off on macOS, where OpenCV windows need the main thread).

---

## AI plugins (optional)

Nothing in this section is imported by the core. Importing `open_ai_hci` never needs `onnxruntime`, `websockets`, Whisper or PyTorch, and a missing dependency produces a message like

```
ONNXGestureClassifier requires the optional package 'onnxruntime' ...
Install it with:  pip install "open-ai-hci[ai]"   (or just: pip install onnxruntime)
```

The classifier and agent *degrade gracefully* (log the hint and switch themselves off) unless you pass `strict=True`; the WebSocket bridge raises the hint when you add it.

### Train your own gesture classifier

1. **Record** labelled landmarks (any mix of labels; include a `none` class of relaxed poses):

   ```bash
   python tools/record_gestures.py --labels fist,open,peace,none --out data/gestures.csv
   # keys: 1-9 choose label · SPACE start/stop (3 s countdown) · q save and quit
   # also: --label fist --source clip.mp4 --auto   (record from a video, no window)
   # formats by extension: .csv · .jsonl · .json
   ```

2. **Train** anything that takes 63 features. Features are wrist-relative, scale-normalised, and left hands are mirrored so one model serves both hands (`open_ai_hci.features`, shared by recorder and classifier so training and inference can never drift):

   ```python
   import json, numpy as np
   from sklearn.neural_network import MLPClassifier
   from sklearn.model_selection import train_test_split
   from skl2onnx import to_onnx
   from open_ai_hci.recording import load_dataset

   X, y, _ = load_dataset("data/gestures.csv")           # X: (n, 63) float32
   labels = sorted(set(y))
   y_idx = np.array([labels.index(v) for v in y])
   X_tr, X_te, y_tr, y_te = train_test_split(X, y_idx, test_size=0.2, random_state=0)
   model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500).fit(X_tr, y_tr)
   print("accuracy:", model.score(X_te, y_te))

   onnx_model = to_onnx(model, X[:1], options={id(model): {"zipmap": False}}, target_opset=15)
   open("gesture.onnx", "wb").write(onnx_model.SerializeToString())
   json.dump(labels, open("gesture.labels.json", "w"))    # picked up automatically
   ```

   Using PyTorch instead? Export with `torch.onnx.export` to a model with input `(1, 63)` and probabilities or logits out.

3. **Use it:**

   ```python
   hci.add_processor(ONNXGestureClassifier("gesture.onnx", min_confidence=0.7, stable_frames=3))
   hci.on("gesture_fist", lambda e: print("fist!", e.confidence))
   ```

   Predictions are debounced (`stable_frames`), thresholded (`min_confidence`), and the `none` label is treated as "no gesture". Multi-output models (scikit-learn exports return `[label, probabilities]`) are handled automatically.

### Voice, VLM and intent fusion

```python
from open_ai_hci import MultimodalAgent

agent = MultimodalAgent(
    voice=True,                                   # microphone + faster-whisper (pip install open-ai-hci[voice])
    vlm=lambda frame_bgr, prompt: my_model(frame_bgr, prompt),     # optional: any callable returning text
    vlm_intent_parser=lambda text: ...,           # optional: turn VLM answers into Intents
)
hci.add_processor(agent)
hci.on("intent", lambda e: print(e.intent, e.args, e.context))    # context: cursor x/y, pinching, gesture, hand
agent.ask("What is on screen?")                   # runs on a background thread; result → "vlm_result" event
agent.submit_text("scroll down")                  # or feed any speech-to-text / chat box
```

Built-in phrases map to intents that the mouse and keyboard actions execute out of the box: *click, double click, right click, scroll up/down, copy, paste, undo, select all, new tab, close tab, go back, press enter, type …, stop listening*. Unknown speech is **never** guessed at; it only produces a HUD note. Swap `intent_parser=` for your own (including an LLM call), add `fusers=[...]` to veto or edit intents using live gesture state, and `require_hand_for=[...]` to gate intents on a visible hand.

---

## WebSocket bridge

```python
hci.add_action(WebSocketBridge(host="127.0.0.1", port=8765, stream_landmarks=True))
```

Messages are JSON text frames. **There is no authentication**, so the default bind is localhost only; think before binding `0.0.0.0`.

```jsonc
{"type":"hello","version":"0.1.0","events":["pinch_start", ...],"landmarks":true}
{"type":"event","name":"pinch_start","timestamp":1730000000.12,"frame":42,"source":"gesture_rules",
 "data":{"x":960.0,"y":540.0,"distance":38.2,"handedness":"Right"}}
{"type":"frame","frame":42,"width":1280,"height":720,"fps":29.8,"pinch":"OPEN",
 "cursor":{"x":960.0,"y":540.0,"active":true},
 "hands":[{"handedness":"Right","score":0.98,"landmarks":[[0.51,0.62,-0.01], ...21 points...]}],
 "faces":[{"nose":[640,360],"ear":null,"head_pose":null}]}
```

Client → server: `{"type":"subscribe","events":["pinch_start","frame"]}` narrows that client (`["*"]` = all) and `{"type":"ping"}` answers `{"type":"pong"}`. Landmarks are normalised 0–1; `frame` messages are throttled by `max_stream_hz`. Run `python examples/03_websocket_stream.py` and `... --client` to see it live.

---

## Examples and tools

| File | What it shows |
|---|---|
| `examples/01_mouse_hud_demo.py` | The prototype, rebuilt on the SDK, every threshold spelled out |
| `examples/02_custom_callbacks.py` | Decorators, one-shot handlers, custom events, hotkey bindings |
| `examples/03_websocket_stream.py` | Stream events and landmarks to Unity / web / Godot; includes a test client |
| `tools/record_gestures.py` | Record labelled landmarks for training |

## Project layout

```
open_ai_hci/
  engine.py        orchestration loop, FPS manager, error isolation
  event_bus.py     typed pub/sub
  config.py        dataclass config, YAML/JSON, calibration profiles
  sensors/         hand_sensor · face_sensor (blink, head pose) · pose_sensor · MediaPipe backends
  processors/      smoothing · gesture_rules · ai/ (onnx_classifier, multimodal_agent)
  actions/         os_mouse · os_keyboard · websocket_bridge
  ui/hud.py        diagnostic overlay
  features.py      landmark features shared by training and inference
  recording.py     dataset writer/loader
tools/  examples/  tests/
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite needs no camera, display or model downloads: detectors and PyAutoGUI are replaced by scripted fakes, and the MediaPipe Tasks adapters run against the real installed MediaPipe classes. It covers the rule math (including the prototype-equivalence replay), event bus, smoothing filters, config, the engine loop on synthetic video, actions, the WebSocket server with a real client, the AI plugins (including a real ONNX round trip), and the HUD.

## Troubleshooting

- **`python -m open_ai_hci doctor`** reports what is missing.
- **Camera does not open**: try `camera.source = 1`; close other apps using it; on Windows try `camera.backend = cv2.CAP_DSHOW`.
- **macOS**: grant your terminal *Camera* and *Accessibility* permission (System Settings → Privacy & Security), or the cursor will not move. Drags use drag events automatically.
- **Linux**: PyAutoGUI needs X11 (on Wayland, run the app under XWayland or use `--no-mouse` and the WebSocket / keyboard actions).
- **`cv2.imshow` errors**: you probably have `opencv-python-headless` installed alongside `opencv-python`; keep only `opencv-python` for the HUD.
- **MediaPipe versions**: releases that still ship `mp.solutions` use it (matching the prototype). Newer releases dropped it, and the framework switches to the MediaPipe Tasks API, which downloads up to three small `.task` model files (hand, face, and pose if enabled) once into `~/.cache/open_ai_hci/models` (override with `MediaPipeConfig.model_dir`, or point `hand_model_path` / `face_model_path` / `pose_model_path` at local files for offline use). Landmark topology is identical; tracking can differ slightly between the two.
- **Jittery cursor**: use `HCIConfig.from_profile("precise")`, or lower `smoothing.alpha` (EMA) / `smoothing.one_euro_min_cutoff` (One-Euro).
- **Accidental clicks**: lower `hand.pinch_threshold_px`, or add `hand.pinch_release_margin_px` hysteresis.

## Contributing

New sensors, models and actions are very welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
