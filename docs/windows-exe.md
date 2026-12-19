# The Windows executable

Every release carries `open-ai-hci-vX.Y.Z-windows-x64.exe`, built and smoke-tested on a Windows machine by GitHub Actions: one file, no Python, no install.

| You do | You get |
|---|---|
| Double-click it | the **desktop control panel** (its console window is hidden) |
| Run it from a terminal with arguments: `doctor`, `selftest`, `--websocket --ws-token S` ... | the normal **command line** |

Inside: the core, the GUI, the WebSocket bridge, the ONNX runtime (custom gesture models), dwell click, the audit log and the Record button. **Not** inside: the built-in offline LLM (`llama-cpp-python`), voice commands, the *Train Model* button (scikit-learn) and plugins installed with `pip` (the exe cannot see your Python packages). For those, use the pip install. Ollama / LM Studio / cloud LLMs work (they need no extra package).

Things to expect: the file is large (about 150 MB) because MediaPipe is bundled; the **first start takes several seconds** while it unpacks itself; MediaPipe's small model files download once into `~/.cache/open_ai_hci/models` (use the `mediapipe.*_model_path` settings for offline machines); and because the exe is **not code-signed**, Windows SmartScreen may say *Windows protected your PC* (*More info* → *Run anyway*), and some antivirus tools flag any PyInstaller program. If in doubt, build it yourself or use `pip`. The exe is checked on a Windows CI machine (version, selftest, the Record re-launch path, the control panel staying open) but not with a real camera there: run `selftest --hardware` on your own PC.

### Build the exe yourself

```powershell
pip install ".[ai,gui]" pyinstaller
pyinstaller --noconfirm --onefile --name open-ai-hci --collect-all mediapipe --collect-submodules open_ai_hci --collect-submodules websockets --hidden-import pyautogui --hidden-import PIL.ImageTk --hidden-import onnxruntime --exclude-module pkg_resources --exclude-module setuptools --exclude-module sklearn --exclude-module skl2onnx --exclude-module torch tools/exe_entry.py
dist\open-ai-hci.exe selftest
```

This is what `.github/workflows/release.yml` runs. `tools/exe_entry.py` is the entry point: no arguments opens the GUI, any arguments run the CLI, and `-m open_ai_hci ...` is accepted because the GUI's Record dialog starts `sys.executable -m open_ai_hci record`.
