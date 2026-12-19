# Desktop GUI and integrations

## Live Camera View

The GUI's **Live Camera View** tab shows the mirrored camera feed with switchable overlays: left hand (blue) and right hand (green) skeletons with `LEFT` / `RIGHT` labels, the 33-joint body skeleton, object boxes with `label NN%`, and the cursor target with the pinch status. Check boxes: **Show Left/Right Hands**, **Show All Body Joints (Pose)**, **Detect Background Objects**; they start the matching sensor live. Frames are only drawn while the tab is open. The same drawing code (`open_ai_hci.ui.overlay`) powers the OpenCV HUD.

## Unity and browser integrations

Start the bridge with `open-ai-hci run --websocket` (or the GUI's *WebSocket Bridge* switch and port in the Engine tab; it listens on `127.0.0.1` only), then:

- **Air drawing (browser):** open `integrations/web/air-draw.html` and press Connect. Pinch to draw with the point between thumb and index finger, make the right-click gesture to undo, and use two-hand zoom to change the pen size. The mouse works too, so you can try the page without a camera. Start the bridge with `open-ai-hci run --websocket --no-mouse` so your real cursor stays put.
- **Browser:** open `integrations/web/demo.html` for a live 21-point hand skeleton (plus body and objects); `integrations/web/open-ai-hci.js` is a dependency-free client (`new OpenAIHCI(url).on("zoom", ...)`).
- **Unity:** copy `integrations/unity/OpenAIHCIReceiver.cs` into `Assets/`, add the component to a GameObject and subscribe to `EventReceived` / `FrameReceived` (callbacks run on the main thread). Desktop and mobile players; WebGL builds use the JavaScript client.

## Desktop GUI

```bash
open-ai-hci gui                         # or: python examples/06_desktop_gui.py
open-ai-hci gui --config my.yaml --autostart
```

A tabbed control panel built on the standard library's `tkinter` (no extra dependencies):

| Tab | What it does |
|---|---|
| **Engine Controls** | Start / Stop / Pause, and a live `Running` / `Paused` / `Stopped` status with FPS |
| **Core Vision & Gestures** | Hand Cursor, Pinch Left-Click, Middle-Pinch Right-Click, Open-Palm Pause Toggle, Diagnostic HUD; sliders for Cursor Smoothing (0.05 to 0.80) and Pinch Threshold (20 to 80 px) that apply **live** |
| **Custom ONNX AI Model** | Enable a model, pick the `.onnx` file, confidence slider (0.50 to 0.95), **Record Gesture** and **Train Model** buttons (they run `open-ai-hci record` / `train`; a trained model is selected automatically) |
| **LLM Integration** | Enable the router; provider dropdown (default **Built-in Offline Micro-LLM (No external app)**, then Ollama, LM Studio, Custom OpenAI-Compatible URL, OpenAI, Anthropic, Google Gemini). The built-in model has a size dropdown (`Qwen2.5-0.5B (Fast, ~400MB)`, `Qwen2.5-1.5B (Smarter, ~980MB)`, `Custom .gguf file...`) and a **Download / Load Model** button with progress; the others auto-fill the Base URL and model and have a masked API key field. **Test Connection** with a green / red badge, and a box to try a command |
| **Live Camera View** | The camera with switchable overlays: left / right hand skeletons, body joints, object boxes, cursor target and pinch status |
| **App Profiles** | Bind gestures to hotkeys per application; the profile follows the active window |

The **Engine Controls** tab also holds the **WebSocket Bridge** switch and port for the Unity / browser integrations, and lists any optional sensor (pose, objects) that could not start.

**Save Profile** writes everything to `config.yaml`. The API key is only written if you tick *Remember the key* (it is then plain text); otherwise set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`. Camera, HUD, ONNX and LLM changes take effect after Stop, then Start; sliders and gesture check boxes apply instantly. The camera can only be used by one program, so Record Gesture asks you to stop the engine first. On macOS the HUD window cannot run next to the GUI (OpenCV needs the main thread), so that check box is disabled there.

## WebSocket bridge

```python
hci.add_action(WebSocketBridge(host="127.0.0.1", port=8765, stream_landmarks=True))
```

Or without code: `open-ai-hci run --websocket [--ws-port 9000]`, `websocket.enabled: true` in `config.yaml`, or the GUI's Engine tab. Ready-made clients live in `integrations/` (browser demo + JS library, Unity C# receiver).

Messages are JSON text frames. By default the bridge listens on localhost only and needs no credentials; set a **token** to require one (and to bind any other address): see [Bridge security](plugins-and-security.md#bridge-security-and-the-audit-log).

```jsonc
{"type":"hello","version":"0.4.0","events":["pinch_start", ...],"landmarks":true}
{"type":"event","name":"pinch_start","timestamp":1730000000.12,"frame":42,"source":"gesture_rules",
 "data":{"x":960.0,"y":540.0,"distance":38.2,"handedness":"Right"}}
{"type":"frame","frame":42,"width":1280,"height":720,"fps":29.8,"pinch":"OPEN",
 "cursor":{"x":960.0,"y":540.0,"active":true},
 "hands":[{"handedness":"Right","score":0.98,"landmarks":[[0.51,0.62,-0.01], ...21 points...]}],
 "faces":[{"nose":[640,360],"ear":null,"head_pose":null}],
 "poses":[{"landmarks":[[0.5,0.2,-0.3], ...33 points...],"visibility":[0.99, ...]}],     // only with pose.enabled
 "objects":[{"label":"cup","score":0.87,"bbox":[100,100,150,120]}]}                       // only with object.enabled
```

Client → server: `{"type":"auth","token":"..."}` (first message, only when a token is set), `{"type":"subscribe","events":["pinch_start","frame"]}` narrows that client (`["*"]` = all) and `{"type":"ping"}` answers `{"type":"pong"}`. Landmarks are normalised 0–1; `frame` messages are throttled by `max_stream_hz`. Run `python examples/03_websocket_stream.py` and `... --client` to see it live.
