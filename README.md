# open-ai-hci

[![tests](https://github.com/TheOnlyGooseBall/open-ai-hci/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/TheOnlyGooseBall/open-ai-hci/actions/workflows/tests.yml)
[![latest release](https://img.shields.io/github/v/release/TheOnlyGooseBall/open-ai-hci)](https://github.com/TheOnlyGooseBall/open-ai-hci/releases/latest)
[![Windows exe](https://img.shields.io/badge/Windows-.exe%20download-0078D6?logo=windows&logoColor=white)](https://github.com/TheOnlyGooseBall/open-ai-hci/releases/latest)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/getting-started.md)
[![license MIT](https://img.shields.io/github/license/TheOnlyGooseBall/open-ai-hci)](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/LICENSE)
<!-- PyPI badges go here once the package is published:
[![PyPI](https://img.shields.io/pypi/v/open-ai-hci)](https://pypi.org/project/open-ai-hci/)
[![Python](https://img.shields.io/pypi/pyversions/open-ai-hci)](https://pypi.org/project/open-ai-hci/) -->

**Turn any webcam into a programmable touchless input device.** Hand and face gestures go in; mouse, keyboard and WebSocket events come out. Everything runs offline on your own computer: no cloud service, no API key, no account.

<!-- DEMO GIF: add a 10-15 second recording here, for example
![open-ai-hci demo](docs/assets/demo.gif)
(PyPI shows this README too, so use the full https://raw.githubusercontent.com/... address of the file once it is on main.) -->

```python
from open_ai_hci import HCIEngine

hci = HCIEngine()
hci.on("pinch_start", lambda event: print("Pinched!", event))
hci.run(show_hud=True)
```

That is a working touchless mouse. Your index finger moves the cursor, a thumb and index pinch left-clicks and drags, a thumb and middle-finger pinch right-clicks, and an open palm held for a second pauses or resumes control. Prefer buttons to code? Run `open-ai-hci gui` for a desktop control panel.

> **Fast by default, AI by choice.** The core uses plain computer vision (OpenCV, MediaPipe and geometry), so there is no neural runtime to install and no network call in the loop. Custom ONNX gesture models, voice commands and a local language model are optional extras that never load unless you ask for them. `open-ai-hci` is an independent open-source project and is not affiliated with OpenAI.

## Who it is for

- **Accessibility.** Hands-free pointing with dwell click (hold still to click), tunable pinch thresholds and smoothing for tremor, and a pause gesture. [Details](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/accessibility.md)
- **Spatial and creative apps.** Stream hand landmarks and gesture events over a WebSocket (token protected) to Unity or a web page, with ready-made clients. No computer-vision code on your side. [Details](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/integrations.md)
- **Productivity workflows.** Gesture profiles that switch by themselves with the app you are using, plus your own gestures trained from data you record yourself and bound to hotkeys. [Details](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/gestures-and-profiles.md)

## Install

**Windows, no Python:** download `open-ai-hci-vX.Y.Z-windows-x64.exe` from the [latest release](https://github.com/TheOnlyGooseBall/open-ai-hci/releases/latest) and double-click it. It opens the control panel. ([About the exe](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/windows-exe.md); it is not code-signed, so Windows may ask you to confirm.)

**Python 3.10+, any system:** use a wheel from the [releases page](https://github.com/TheOnlyGooseBall/open-ai-hci/releases) or a clone.

```bash
pip install open_ai_hci-0.4.0-py3-none-any.whl     # wheel from a release; add [ai,gui] for extras
# or
git clone https://github.com/TheOnlyGooseBall/open-ai-hci
cd open-ai-hci
pip install -e ".[ai,gui]"
python -m open_ai_hci doctor                       # checks your setup
```

`pip install open-ai-hci` from PyPI is not live yet. [All install options](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/getting-started.md)

## Try it

```bash
python -m open_ai_hci                    # touchless mouse with the diagnostic HUD
python -m open_ai_hci --no-mouse         # tracking and HUD only; your cursor is untouched
python -m open_ai_hci gui                # desktop control panel
python -m open_ai_hci selftest           # end-to-end check, no camera needed
```

Draw in the air in your browser: run `python -m open_ai_hci run --websocket --no-mouse`, then open `integrations/web/air-draw.html` and press Connect. Pinch to draw, right-click gesture to undo.

Press **q** in the preview window to quit. Safety: throw the physical mouse into any screen corner to stop immediately.

## What you get

- Touchless mouse: move, left-click and drag, right-click, scroll, pause and resume, two-hand zoom, left and right hand events
- A desktop control panel with a Live Camera View, and a diagnostic HUD
- Dwell click, adjustable smoothing (EMA, One-Euro, Kalman) and per-app profiles
- Your own gestures: record, train, export to ONNX, load it back in ([how](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/ai-plugins.md))
- Optional offline assistant: a built-in small language model, or Ollama, LM Studio and cloud models, that turns a gesture plus a spoken or typed command into actions
- Optional hand, face, body-pose and object tracking
- A WebSocket bridge with a token and origin check, an audit log of everything it did, and clients for Unity and the browser
- A plugin system: add sensors, processors and actions from separate pip packages ([how](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/plugins-and-security.md))
- A Windows `.exe`, an end-to-end `selftest`, and a test suite that runs on Linux, Windows and macOS

## How it works

```
Camera -> SENSORS (hand, face, pose, objects) -> PROCESSORS (smoothing, gesture rules, AI plugins)
       -> EVENT BUS  hci.on("pinch_start", fn)  -> ACTIONS (mouse, keyboard, WebSocket, your own)
```

Every piece is a small class with one job, and a plugin that raises an error is isolated so the loop keeps running. [Architecture, events and custom pipelines](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/how-it-works.md)

## Documentation

| Page | Covers |
| --- | --- |
| [Getting started](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/getting-started.md) | every install option, running it, versions and downloads |
| [How it works](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/how-it-works.md) | pipeline, default behaviour, the event list, building your own pipeline |
| [Configuration](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/configuration.md) | all settings, profiles, smoothing |
| [Gestures, profiles, objects and pose](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/gestures-and-profiles.md) | per-app profiles, two-hand gestures, tracking |
| [Accessibility](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/accessibility.md) | dwell click |
| [AI, LLM and voice](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/ai-plugins.md) | custom gestures, the offline model, voice and vision |
| [Desktop GUI and integrations](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/integrations.md) | control panel, WebSocket bridge, Unity and browser clients |
| [Plugins, security and audit](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/plugins-and-security.md) | writing a plugin, bridge token, audit log |
| [Windows executable](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/windows-exe.md) | what is inside, limits, building it yourself |
| [Troubleshooting](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/troubleshooting.md) | cameras, permissions, jitter, accidental clicks |
| [Development](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/docs/development.md) | examples, project layout, running the tests |

The [CHANGELOG](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/CHANGELOG.md) lists what changed in each version.

## Contributing

New sensors, models and actions are welcome. Start with [CONTRIBUTING.md](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/CONTRIBUTING.md), or pick a [good first issue](https://github.com/TheOnlyGooseBall/open-ai-hci/labels/good%20first%20issue).

## License

MIT, see [LICENSE](https://github.com/TheOnlyGooseBall/open-ai-hci/blob/main/LICENSE).
