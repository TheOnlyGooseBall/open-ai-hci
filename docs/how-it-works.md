# How it works

```
 Camera ──► frame (mirrored, BGR + RGB)
              │
   ┌──────────▼───────────┐   HandSensor · FaceSensor · PoseSensor · your sensor
   │       SENSORS        │   → fill ctx.hands / ctx.faces / ctx.poses / ctx.extras
   └──────────┬───────────┘
   ┌──────────▼───────────┐   SmoothingProcessor        (EMA / One-Euro / Kalman cursor)
   │      PROCESSORS      │   GestureRulesProcessor     (pinch, right pinch, pause, drag, scroll, blink)
   │  decide what it MEANS│   ONNXGestureClassifier  ┐  optional AI plugins,
   └──────────┬───────────┘   LLMRouter · VoiceIntent ┘  loaded only if you add them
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

### Default behaviour (v0.2, unchanged in v0.3)

| Behaviour | Default | Config key |
|---|---|---|
| Capture | 1280×720, mirrored | `camera.width/height/mirror` |
| Frame skipping | process every 2nd frame | `camera.frame_skip` |
| Hands | 1 hand, detection/tracking confidence 0.70 | `hand.*` |
| Cursor | index fingertip (landmark 8), EMA smoothing **0.20** | `smoothing.kind/alpha` |
| Left click / drag | thumb tip (4) to **index** tip (8) distance **< 45 px** = button held | `hand.pinch_threshold_px` |
| **Right click** | thumb tip (4) to **middle** tip (12) distance **< 45 px** (a quick tap; 0.5 s cooldown) | `hand.right_pinch_*`, `mouse.right_click_on_pinch` |
| **Pause / resume** | hold an **open palm** for **1 s** (or set `hand.pause_gesture = "fist"`; `"none"` turns it off) | `hand.pause_gesture`, `hand.pause_hold_s` |
| AI right click | a model label called `right_click` (e.g. a peace sign) | `onnx.right_click_label` |
| Hand lost / paused | held button is released, cursor stays put | |
| HUD | dark info box, colour-coded pinch state (green = holding, yellow = right click, magenta = paused, orange = open, red = no hand), pause progress bar and banner, 1 s action banner | `hud.*` |
| Failsafe | PyAutoGUI corner failsafe on | `mouse.failsafe` |

When two fingers touch the thumb at once, the closer one wins and keeps ownership until released, so a left drag never turns into a right click halfway through.

**Head-flick right click was removed from the default profile.** A nodding or head-turning user kept clicking by accident, and it needed a face model running on every frame. The face sensor is now **off** unless you ask for it (`face.enabled = True`; blink and head pose still work). To bring the flick back: `HCIConfig(face=FaceConfig(enabled=True, flick_enabled=True), mouse=MouseConfig(right_click_on_flick=True))`, or use `HCIConfig.from_profile("prototype")` for the exact v0.1.0 behaviour (flick on, no middle pinch, no pause gesture).

**Deliberate differences from the single-file prototype** (all configurable):

- The first cursor sample is used as-is instead of gliding in from the top-left corner (the prototype's EMA started at `(0, 0)`).
- Cursor targets are kept 2 px inside the screen (`OSMouseAction(clamp_margin=...)`) so a hand at the edge of the camera view cannot trip the failsafe by accident.
- Pixel thresholds scale with the capture width relative to 1280 (factor 1.0 at 1280 px), so a camera that refuses 1280×720 behaves consistently.
- A clear error replaces the silent failure when the camera cannot be opened.
- Mouse-wheel amounts are converted to the platform's unit (Windows counts 120 per notch), so "scroll down" scrolls a sensible amount everywhere.
- Additions: `pinch_end` / `drag_*` / `right_pinch_*` / `right_click` / `control_paused` / `control_resumed` events and everything under [AI plugins](ai-plugins.md#ai-plugins-optional).

The `prototype` profile is pinned by a test that replays 600 random frames through both the framework and a verbatim copy of the prototype's logic and asserts identical mouse and click decisions.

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
| `right_pinch_start` / `right_pinch_end` | `x, y, distance` / `reason, x, y` | thumb + middle finger touch / release |
| `left_hand_pinch_*`, `right_hand_pinch_*`, `zoom*`, `objects_detected`, `app_changed`, `app_profile_changed` | see [Gestures, profiles, objects and pose](gestures-and-profiles.md) | two-hand mode, object sensor, per-app profiles |
| `dwell_progress` / `dwell_click` / `dwell_cancel` | `progress, x, y` / `x, y, button` / – | dwell click is on and the cursor is resting ([dwell click](accessibility.md#dwell-click-accessibility)) |
| `right_click` | `x, y, via ("pinch" / "flick" / "ai_gesture")` | any right-click source fired (the mouse action listens to this) |
| `control_paused` / `control_resumed` | `via ("open_palm" / "two_fists" / ...)` | the pause pose was held, both fists were shown, or `hci.pause()` / `hci.resume()` was called |
| `head_flick`, `head_flick_left`, `head_flick_right` | `direction, dx, dy, x, y` | sharp horizontal nose flick (opt-in: `face.flick_enabled`) |
| `blink` | `ear` | a blink (`face.enable_blink = True`) |
| `scroll_start` / `scroll` / `scroll_end` | `amount` (wheel clicks, + is up) | two-finger scroll pose (`hand.scroll_enabled = True`) |
| `gesture`, `gesture_<label>`, `gesture_end` | `gesture, confidence, previous, handedness` | ONNX classifier |
| `voice_command` / `intent` / `vlm_result` | see [voice and intent fusion](ai-plugins.md#voice-vlm-and-intent-fusion) | voice / VLM / LLM plugins |
| `llm_response` / `llm_error` | `text, actions, rejected, latency_ms` / `message` | the [LLM router](ai-plugins.md#llm-intent--action-router) answered or failed |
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
