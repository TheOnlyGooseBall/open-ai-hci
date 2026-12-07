"""Command line entry point: ``python -m open_ai_hci`` (or the ``open-ai-hci`` script).

Examples::

    open-ai-hci                                 # touchless mouse with the HUD
    open-ai-hci --profile precise               # One-Euro smoothing, every frame
    open-ai-hci --profile prototype             # v0.1 behaviour (head-flick right click)
    open-ai-hci --no-mouse                      # tracking + HUD only, cursor untouched
    open-ai-hci --config config.yaml            # settings saved by the GUI
    open-ai-hci doctor                          # check the installation
    open-ai-hci selftest                        # end-to-end self test, no camera needed (--hardware adds the camera)
    open-ai-hci plugins                         # list installed third-party plugins
    open-ai-hci --dwell                         # accessibility: hold the cursor still to click
    open-ai-hci --websocket --ws-token SECRET   # WebSocket bridge that requires a token
    open-ai-hci --audit audit.jsonl             # log every click / key / intent that was performed
    open-ai-hci gui                             # desktop control panel (tkinter)
    open-ai-hci record --label right_click --samples 150    # record a custom gesture
    open-ai-hci train --data data/gestures.csv --out models/gestures.onnx
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
from collections.abc import Sequence

from ._optional import is_available
from ._version import __version__
from .config import PROFILES, HCIConfig


def _doctor() -> int:
    print(f"open-ai-hci {__version__}  |  Python {platform.python_version()}  |  {platform.platform()}")
    ok = True

    def line(label: str, status: str, good: bool = True) -> None:
        nonlocal ok
        ok = ok and good
        print(f"  [{'ok' if good else '!!'}] {label:<22} {status}")

    for mod, label in (("cv2", "opencv-python"), ("numpy", "numpy"), ("mediapipe", "mediapipe")):
        try:
            m = importlib.import_module(mod)
            line(label, getattr(m, "__version__", "installed"))
        except Exception as exc:
            line(label, f"MISSING ({exc})", False)
    try:
        import mediapipe as mp

        if hasattr(mp, "solutions"):
            line("mediapipe backend", "legacy (mp.solutions), models are bundled")
        else:
            from ._models import MODEL_URLS, cache_dir

            line("mediapipe backend", "tasks (needs small .task model files)")
            for kind in ("hand", "face"):
                cached = (cache_dir() / MODEL_URLS[kind].rsplit("/", 1)[-1]).is_file()
                print(f"       {kind + ' model':<20} {'cached' if cached else 'not cached yet: downloaded on first run (or set MediaPipeConfig.' + kind + '_model_path)'}")
    except Exception:
        pass
    try:
        from .actions._pyautogui import load_pyautogui

        size = load_pyautogui().size()
        line("pyautogui / display", f"{size[0]}x{size[1]}")
    except Exception as exc:
        line("pyautogui / display", str(exc).splitlines()[0], False)

    print("Optional extras (not required for the core):")
    for mod, extra in (
        ("onnxruntime", "ai"),
        ("websockets", "ai"),
        ("llama_cpp", "local-llm"),
        ("huggingface_hub", "local-llm"),
        ("PIL", "gui"),
        ("faster_whisper", "voice"),
        ("sounddevice", "voice"),
        ("sklearn", "train"),
        ("skl2onnx", "train"),
        ("yaml", "yaml"),
    ):
        have = is_available(mod)
        print(f"  [{'ok' if have else '--'}] {mod:<22} {'installed' if have else f'pip install open-ai-hci[{extra}]'}")
    gui = is_available("tkinter")
    print(f"  [{'ok' if gui else '--'}] {'tkinter (desktop GUI)':<22} {'installed' if gui else 'not available: install your OS package (Linux: sudo apt install python3-tk)'}")
    try:
        from . import plugins

        found = plugins.discover()
        print(f"Plugins: {len(found)} installed" + (" (" + ", ".join(p.name for p in found) + "); enable with --plugin NAME" if found else ""))
    except Exception:  # pragma: no cover - never let plugin metadata break the diagnosis
        pass
    print("LLM router: the built-in offline model needs `pip install open-ai-hci[local-llm]` (llama-cpp-python; the ~400 MB model")
    print("            downloads once on first use). Ollama / LM Studio / cloud models need no package (plain HTTP);")
    print("            set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY for cloud models.")
    return 0 if ok else 1


SUBCOMMANDS = ("record", "train", "gui", "selftest")


def _plugins() -> int:
    from . import plugins

    found = plugins.discover()
    if not found:
        print("No open-ai-hci plugins installed. A plugin is a pip package that registers a sensor, processor or action under the")
        print("entry-point groups open_ai_hci.sensors / .processors / .actions (see open_ai_hci/plugins.py).")
        return 0
    print(f"{len(found)} plugin(s) installed (enable one with --plugin NAME or plugins.load in the config):")
    for p in found:
        print(f"  {p.layer:<10} {p.name:<20} {p.target}   [{p.distribution or 'unknown package'}]")
    return 0


def _subcommand(name: str, argv: list[str]) -> int:
    """``record`` / ``train`` / ``gui`` / ``selftest`` own their arguments, so hand them over untouched."""
    if name == "record":
        from .record import main as sub_main
    elif name == "selftest":
        from .selftest import main as sub_main
    elif name == "train":
        from .training import main as sub_main
    else:
        from .ui.gui import main as sub_main
    return sub_main(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in SUBCOMMANDS:
        return _subcommand(args_list[0], args_list[1:])
    parser = argparse.ArgumentParser(
        prog="open-ai-hci",
        description="Touchless mouse demo and diagnostics.",
        epilog="Other commands: record (capture a custom gesture), train (train an ONNX model from it), gui (desktop control panel). "
        "Try `open-ai-hci record --help`.",
    )
    parser.add_argument("command", nargs="?", choices=["run", "doctor", "plugins"], default="run")
    parser.add_argument("--version", action="version", version=f"open-ai-hci {__version__}")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="built-in calibration profile")
    parser.add_argument("--config", help="path to a .json/.yaml config written by HCIConfig.save()")
    parser.add_argument("--camera", help="camera index or video file/URL")
    parser.add_argument("--no-hud", action="store_true", help="run without the preview window")
    parser.add_argument("--no-mouse", action="store_true", help="do not control the OS cursor")
    parser.add_argument("--websocket", action="store_true", help="start the WebSocket bridge on 127.0.0.1 (Unity / browser demo)")
    parser.add_argument("--ws-port", type=int, default=None, help="WebSocket bridge port (default 8765)")
    parser.add_argument("--two-hand", action="store_true", help="track both hands: pinch-zoom, two-fist pause, left / right events")
    parser.add_argument("--pose", action="store_true", help="also track the 33-joint body skeleton")
    parser.add_argument("--objects", action="store_true", help="also detect background objects (downloads a small model once)")
    parser.add_argument("--ws-token", default=None, help="shared secret WebSocket clients must present (or set OPEN_AI_HCI_WS_TOKEN)")
    parser.add_argument("--dwell", action="store_true", help="accessibility: hold the cursor still for a moment to click")
    parser.add_argument("--audit", metavar="FILE", default=None, help="write a JSON-lines audit log of performed actions to FILE")
    parser.add_argument("--plugin", action="append", default=[], metavar="NAME", help="enable an installed plugin (repeatable)")
    parser.add_argument("--apps", action="store_true", help="switch gesture profiles per application (profiles live in the config file)")
    args = parser.parse_args(args_list)

    if args.command == "doctor":
        return _doctor()
    if args.command == "plugins":
        return _plugins()

    from .engine import HCIEngine

    if args.config:
        cfg = HCIConfig.load(args.config)
    else:
        cfg = HCIConfig.from_profile(args.profile or "default")
    if args.camera is not None:
        cfg.camera.source = int(args.camera) if args.camera.isdigit() else args.camera
    if args.no_mouse:
        cfg.mouse.enabled = False
    if args.websocket or args.ws_port is not None:
        cfg.websocket.enabled = True
        if args.ws_port is not None:
            cfg.websocket.port = args.ws_port
    if args.ws_token:
        cfg.websocket.token = args.ws_token
    cfg.dwell.enabled = cfg.dwell.enabled or args.dwell
    if args.audit:
        cfg.audit.enabled, cfg.audit.path = True, args.audit
    for plugin_name in args.plugin:
        if plugin_name not in cfg.plugins.load:
            cfg.plugins.load.append(plugin_name)
    cfg.hand.two_hand_enabled = cfg.hand.two_hand_enabled or args.two_hand
    cfg.pose.enabled = cfg.pose.enabled or args.pose
    cfg.object.enabled = cfg.object.enabled or args.objects
    cfg.apps.enabled = cfg.apps.enabled or args.apps
    try:
        cfg.validate()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        hci = HCIEngine(cfg)
        print(
            "open-ai-hci running. Pinch (thumb + index) = left click/drag, thumb + middle finger = right click, "
            "hold an open palm (or show two fists with --two-hand) to pause/resume. Press 'q' to quit."
        )
        hci.run(show_hud=not args.no_hud)
    except (RuntimeError, ImportError, OSError, ValueError) as exc:  # missing camera / display / model / dependency / bad plugin or token
        print(f"error: {exc}", file=sys.stderr)
        print("Run `python -m open_ai_hci doctor` to diagnose your setup.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
