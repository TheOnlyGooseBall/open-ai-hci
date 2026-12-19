# Development

## Selftest

```bash
open-ai-hci selftest                       # no camera, no display, no network
open-ai-hci selftest --hardware --camera 0 # also the real camera and the real MediaPipe models
```

Software checks push synthetic hand frames through the real pipeline (config round trip, pinch to click, dwell, audit log, WebSocket token, plugins). `--hardware` grabs real frames, reports whether a hand and a face were seen and the median / p95 latency per frame. Exit code 1 on any failure, so it works in scripts and CI.

## Examples and tools

| File | What it shows |
|---|---|
| `examples/01_mouse_hud_demo.py` | The prototype, rebuilt on the SDK, every threshold spelled out |
| `examples/02_custom_callbacks.py` | Decorators, one-shot handlers, custom events, hotkey bindings |
| `examples/03_websocket_stream.py` | Stream events and landmarks to Unity / web / Godot; includes a test client |
| `examples/04_ai_custom_gestures.py` | Use your own ONNX gestures (peace sign = right click, hotkey per label) |
| `examples/05_llm_multimodal_assistant.py` | Type or speak commands; Ollama / LM Studio / OpenAI / Anthropic / Gemini turn them into actions |
| `examples/06_desktop_gui.py` | The tkinter control panel |
| `tools/record_gestures.py`, `tools/train_gesture_model.py` | Thin wrappers around `open-ai-hci record` / `train` |

## Project layout

```
open_ai_hci/
  engine.py        orchestration loop, FPS manager, error isolation
  event_bus.py     typed pub/sub
  config.py        dataclass config, YAML/JSON, calibration profiles
  plugins.py       entry-point plugin discovery (sensors / processors / actions)
  selftest.py      `open-ai-hci selftest`
  sensors/         hand_sensor · face_sensor (blink, head pose) · pose_sensor · object_sensor · MediaPipe backends
  processors/      smoothing · gesture_rules · dwell · app_context · ai/ (onnx_classifier, llm_router, voice_intent, multimodal_agent)
  actions/         os_mouse · os_keyboard · websocket_bridge · audit_log
  ui/              hud (diagnostic overlay) · overlay (shared drawing) · gui + gui_model (tkinter control panel)
  features.py      landmark features shared by training and inference
  recording.py     dataset writer/loader (`open-ai-hci record`)
  training.py      sklearn -> ONNX trainer (`open-ai-hci train`)
integrations/      unity/OpenAIHCIReceiver.cs · web/open-ai-hci.js + demo.html + air-draw.html
tools/             record / train wrappers · exe_entry.py (entry point of the Windows exe)
examples/  tests/
.github/workflows/ tests.yml (Linux, Windows, macOS) · release.yml (wheel, exe, GitHub release)
CHANGELOG.md  CONTRIBUTING.md
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite blocks real internet access (a test that tries to download a model fails instead of hanging) and every test has a timeout. It needs no camera, display or model downloads: detectors and PyAutoGUI are replaced by scripted fakes, and the MediaPipe Tasks adapters run against the real installed MediaPipe classes. It covers the rule math (including the prototype-equivalence replay), event bus, smoothing filters, config, the engine loop on synthetic video, actions, the WebSocket server with a real client, the AI plugins (including a real ONNX round trip and a training run), the LLM router against mocked HTTP and a real local test server (the built-in model against a mocked `llama_cpp`, so CI needs no model or compiler), per-app profiles, plugins, dwell click, the audit log, the WebSocket token and origin check, the exe entry point, two-hand gestures, the object / pose sensors, the browser client against the real bridge (through Node),  the voice processor, and the HUD. The tkinter tests drive the real window and skip themselves when there is no display (on Linux CI: `xvfb-run pytest`). GitHub Actions runs the suite on Linux, Windows and macOS, plus `open-ai-hci selftest`. Run `open-ai-hci selftest --hardware` on your own machine to check the parts CI cannot: the real camera and MediaPipe.
