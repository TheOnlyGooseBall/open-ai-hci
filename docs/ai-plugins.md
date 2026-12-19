# AI, LLM and voice (optional)

## Built-in offline micro-LLM

`LLMConfig(enabled=True)` now defaults to `provider="builtin"`: a small GGUF model running in-process through `llama-cpp-python` (install with `pip install -e ".[local-llm]"`). It is loaded **once on the router's background thread** (never in the 60 FPS loop), generation is constrained to the `{"actions": [...]}` JSON schema, `n_ctx` is 1024 and `n_threads` is auto-tuned (`llm.n_ctx`, `llm.n_threads`). Choose the size with `llm.model` (`"qwen2.5-0.5b"` fast, `"qwen2.5-1.5b"` smarter) or point `llm.model_path` at any local `.gguf`. All the safety rules of the router below (blocked hotkeys, action allow-list, dry run) apply unchanged. If `llama-cpp-python` is missing the router switches itself off with a one-line hint; nothing else is affected.

## Cursor screenshot for vision models

`llm.include_cursor_crop = True` (off by default) attaches a compressed 512×512 JPEG of the screen around the cursor to the request, taken on the background thread (needs Pillow: `pip install ".[gui]"`). It is only sent to vision-capable providers (Ollama `llava` / `llama3.2-vision`, LM Studio VLMs, OpenAI, Anthropic, Gemini); the built-in text model ignores it. **It sends part of your screen to the provider you chose: a cloud provider receives it over the internet.** `llm.cursor_crop_size` changes the size.

## AI plugins (optional)

Nothing in this section is imported by the core. Importing `open_ai_hci` never needs `onnxruntime`, `websockets`, Whisper or PyTorch, and a missing dependency produces a message like

```
ONNXGestureClassifier requires the optional package 'onnxruntime' ...
Install it with:  pip install "open-ai-hci[ai]"   (or just: pip install onnxruntime)
```

The classifier and agent *degrade gracefully* (log the hint and switch themselves off) unless you pass `strict=True`; the WebSocket bridge raises the hint when you add it.

### Train your own gesture classifier

1. **Record** labelled landmarks. Samples are saved as *normalised, scale-invariant* 21-point features (wrist-relative, divided by hand size, left hands mirrored), so one model serves both hands at any distance from the camera:

   ```bash
   open-ai-hci record --label right_click --samples 150          # e.g. a peace sign
   open-ai-hci record --label none --samples 300                 # relaxed poses: what NOT to fire on
   open-ai-hci record --labels fist,open,peace,none --samples 200 --out data/gestures.csv
   # keys: 1-9 choose label · SPACE start/stop (3 s countdown) · q save and quit; stops by itself at --samples
   # also: --label fist --source clip.mp4 --auto   (record from a video, no window) · --raw keeps raw coordinates
   ```

   Record each gesture from several distances and angles with both hands, and always add a `none` class. Recordings are appended, so you can add labels in separate sessions.

2. **Train and export** (`pip install "open-ai-hci[train]"`):

   ```bash
   open-ai-hci train --data data/gestures.csv --out models/gestures.onnx
   # writes models/gestures.onnx and models/gestures.labels.json, prints accuracy per label,
   # and benchmarks inference (a single sample takes well under a millisecond with onnxruntime)
   ```

   `--model mlp|logreg|forest` picks the classifier. From Python: `from open_ai_hci.training import train_model`. `python tools/train_gesture_model.py` is the same thing. Using PyTorch instead? Export with `torch.onnx.export` to a model with input `(1, 63)` and probabilities or logits out; `open_ai_hci.features` is shared by recorder and classifier so training and inference can never drift.

3. **Use it:**

   ```python
   hci.add_processor(ONNXGestureClassifier("models/gestures.onnx", min_confidence=0.7, stable_frames=3))
   hci.on("gesture_peace", lambda e: print("peace!", e.confidence))
   ```

   or just set `cfg.onnx = OnnxConfig(enabled=True, model_path="models/gestures.onnx")`. Predictions are debounced (`stable_frames`), thresholded (`min_confidence`), and the `none` label is treated as "no gesture". **A label called `right_click` (`onnx.right_click_label`) becomes a normal `right_click` event**, handled exactly like the middle-finger pinch; every other label is available as `gesture_<label>`. `python examples/04_ai_custom_gestures.py` wires the whole thing up.

### LLM intent / action router

`LLMRouter` turns **a command (typed or spoken) + your current hand gesture + the cursor position** into structured actions, and the existing mouse and keyboard actions execute them. It works with the built-in offline model (`pip install -e ".[local-llm]"`) and with local and cloud servers through plain `urllib` (nothing to install for those).

```python
from open_ai_hci import HCIEngine, HCIConfig, LLMConfig, LLMRouter

cfg = HCIConfig(llm=LLMConfig(enabled=True, provider="ollama", model="llama3.2"))
hci = HCIEngine(cfg)                      # the router joins the default pipeline when llm.enabled
hci.get(LLMRouter).submit("open this in a new tab", source="text")
# model says {"actions":[{"action":"hotkey","keys":["ctrl","t"]}]}  ->  intent events  ->  OSKeyboardAction
```

| `llm.provider` | Default endpoint | Key |
|---|---|---|
| `builtin` (default) | none: in-process llama.cpp model, `pip install -e ".[local-llm]"` | none |
| `ollama` | `http://localhost:11434/v1` (OpenAI-compatible; a URL without `/v1` uses the native `/api/chat`) | none |
| `lmstudio` | `http://localhost:1234/v1` | none |
| `openai_compatible` | your `base_url` (vLLM, llama.cpp, LocalAI, ...) | optional |
| `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` | `https://api.anthropic.com` (`/v1/messages`) | `ANTHROPIC_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` |

Actions the model may return: `click`, `double_click`, `right_click`, `move`, `scroll` (`{"action":"scroll","amount":-500}`: 100 is about one wheel notch, negative scrolls down), `hotkey` (`{"action":"hotkey","keys":["ctrl","t"]}`), `press`, `type` and `say`. Examples: *"open this in a new tab"* (the model sees the pointer position and gesture), *"scroll down slowly"*, *"type my email signature"* (set `llm.user_context = {"email_signature": "Best, Sam"}`).

- **Never blocks the 60 FPS loop.** Requests run on one background worker thread; results come back as events (`llm_response`, `llm_error`, `intent`). If the model is slow, extra requests are dropped (`llm.max_pending`), not queued forever.
- **Disabled gracefully.** No key for a cloud provider, or no server on the port: the router logs a one-line reason, switches itself off and the rest of the engine carries on.
- **The model is not trusted.** Answers are validated: unknown actions are rejected, hotkeys in `llm.blocked_hotkeys` (`ctrl+alt+delete`, `win+r`, `alt+f4`, `cmd+q`, `ctrl+shift+esc`) are refused, `type` text is capped at 500 characters, scrolls are clamped, at most `llm.max_actions` run per answer, and `llm.allowed_actions` can narrow the list further. Use `llm.dry_run = True` to see what it *would* do.
- **Keys stay out of files and logs.** Keys come from the environment variables above (or `llm.api_key`, or the GUI field). A key is never sent over plain `http://` to a non-local host, and is redacted from error messages.
- `check_connection(cfg.llm)` (used by the GUI's *Test Connection*) tells you whether the server answers and the key is accepted. `python examples/05_llm_multimodal_assistant.py` is a ready-made assistant (dry run by default).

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

**Voice with `faster-whisper`:** `VoiceIntentProcessor` listens on the microphone (`pip install "open-ai-hci[voice]"`) and routes each phrase by `voice.mode`: `rules` (deterministic keyword rules only), `llm` (always ask the configured LLM) or `rules_then_llm` (the default: rules first, the LLM for anything they do not understand). Enable it with `cfg.voice.enabled = True`.

Built-in phrases map to intents that the mouse and keyboard actions execute out of the box: *click, double click, right click, scroll up/down, copy, paste, undo, select all, new tab, close tab, go back, press enter, type …, stop listening*. Unknown speech is **never** guessed at; it only produces a HUD note. Swap `intent_parser=` for your own (including an LLM call), add `fusers=[...]` to veto or edit intents using live gesture state, and `require_hand_for=[...]` to gate intents on a visible hand.
