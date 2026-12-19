# Getting started

## Install

**Windows, no Python:** download `open-ai-hci-vX.Y.Z-windows-x64.exe` from the [Releases page](https://github.com/TheOnlyGooseBall/open-ai-hci/releases) and double-click it for the control panel (see [The Windows executable](windows-exe.md#the-windows-executable)). **Any platform with Python 3.10+:** use a wheel from the same page or a clone:

```bash
pip install open_ai_hci-0.4.0-py3-none-any.whl     # the wheel attached to a release
```

```bash
git clone https://github.com/TheOnlyGooseBall/open-ai-hci
cd open-ai-hci
pip install -e .              # lightweight core: numpy, opencv-python, mediapipe, pyautogui
pip install -e ".[ai]"        # + onnxruntime, websockets  (custom gesture models, WebSocket bridge)
pip install -e ".[train]"     # + scikit-learn, skl2onnx, onnxruntime  (open-ai-hci train)
pip install -e ".[voice]"     # + faster-whisper, sounddevice  (voice commands)
pip install -e ".[local-llm]" # + llama-cpp-python, huggingface-hub  (built-in offline LLM, see below)
pip install -e ".[gui]"       # + pillow  (smoother Live Camera View; works without it)
pip install -e ".[all]"       # everything optional
```

**Built-in offline LLM (`provider="builtin"`).** Install the extra, then pick *Built-in Offline Micro-LLM* in the GUI's *LLM Integration* tab (it is the default provider) or set `llm.provider = "builtin"`:

```bash
pip install -e ".[local-llm]"      # from a clone (a release wheel works too: pip install "open_ai_hci-0.4.0-py3-none-any.whl[local-llm]")
open-ai-hci gui                    # LLM Integration -> Download / Load Model
```

The first use downloads a small quantised model (**Qwen2.5-0.5B-Instruct, about 400 MB**; or Qwen2.5-1.5B, about 980 MB) once into `~/.cache/open_ai_hci/llm/` (progress is logged and shown in the GUI). After that everything runs offline. `llama-cpp-python` ships prebuilt wheels for most platforms; if `pip` tries to compile it and fails, install a C/C++ compiler (Windows: *Build Tools for Visual Studio*; macOS: `xcode-select --install`; Linux: `build-essential cmake`) or use a prebuilt wheel from the llama-cpp-python project. The core never imports `llama_cpp` unless you select this provider, so `pip install -e .` stays light.

Check your setup at any time:

```bash
python -m open_ai_hci doctor
```

> **PyPI:** `pip install open-ai-hci` works only after the maintainer has published a release to PyPI (it is switched off until then, see [CONTRIBUTING](../CONTRIBUTING.md#releasing)). Until then use a release wheel, `pip install "git+https://github.com/TheOnlyGooseBall/open-ai-hci"`, or a clone.

Requires Python 3.10+, a webcam, and (for OS mouse control) a desktop session. The desktop GUI needs `tkinter`, which ships with Python on Windows and macOS (Debian / Ubuntu: `sudo apt install python3-tk`). LLM routing to Ollama / LM Studio / cloud models needs **no** extra package (standard library only); the built-in offline model needs `.[local-llm]`. See [Troubleshooting](troubleshooting.md#troubleshooting) for macOS permissions and Linux/Wayland notes.

## Try it

```bash
python -m open_ai_hci                    # the prototype behaviour with the diagnostic HUD
python -m open_ai_hci --profile precise  # One-Euro smoothing, every frame processed
python -m open_ai_hci --no-mouse         # tracking + HUD only; your cursor is untouched
python -m open_ai_hci gui                # desktop control panel (same as examples/06_desktop_gui.py)
python -m open_ai_hci --two-hand --pose --objects --websocket   # v0.3 features from the command line
python examples/01_mouse_hud_demo.py
```

Press **q** in the preview window to quit. **Safety:** PyAutoGUI's failsafe is on: throw the *physical* mouse into any screen corner to stop immediately (any held button is released).

## Versions and downloads

Each version is a release on the [Releases page](https://github.com/TheOnlyGooseBall/open-ai-hci/releases) (wheel and source; v0.4.0 and later also the Windows exe). The full list of changes is in the [CHANGELOG](../CHANGELOG.md).

| Version | What it is | Wheel | Windows `.exe` |
|---|---|---|---|
| **0.4.0** | plugins, bridge token / origin check, audit log, dwell click, `selftest`, Windows exe | yes | yes |
| 0.3.0 | built-in offline LLM, per-app profiles, two-hand gestures, pose / objects, Live Camera View, Unity + browser clients | yes | no |
| 0.2.0 | the framework proper: right click, pause gesture, smoothing filters, AI plugins, GUI, WebSocket bridge | yes | no |
| 0.1.0 | the first working touchless-mouse prototype | yes | no |

Upgrading needs no migration: each version only adds features. The one behaviour change in 0.4.0 is that a WebSocket bridge refuses to listen beyond `127.0.0.1` without a token. `open-ai-hci --version` tells you which one you have.
