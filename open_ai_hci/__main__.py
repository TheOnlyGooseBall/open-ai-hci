"""Command line entry point: ``python -m open_ai_hci`` (or the ``open-ai-hci`` script).

Examples::

    python -m open_ai_hci                      # prototype behaviour with the HUD
    python -m open_ai_hci --profile precise    # One-Euro smoothing, every frame
    python -m open_ai_hci --no-mouse           # tracking + HUD only, cursor untouched
    python -m open_ai_hci doctor               # check the installation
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
    for mod, extra in (("onnxruntime", "ai"), ("websockets", "ai"), ("faster_whisper", "voice"), ("sounddevice", "voice"), ("yaml", "yaml")):
        have = is_available(mod)
        print(f"  [{'ok' if have else '--'}] {mod:<22} {'installed' if have else f'pip install open-ai-hci[{extra}]'}")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="open-ai-hci", description="Touchless mouse demo and diagnostics.")
    parser.add_argument("command", nargs="?", choices=["run", "doctor"], default="run")
    parser.add_argument("--version", action="version", version=f"open-ai-hci {__version__}")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="built-in calibration profile")
    parser.add_argument("--config", help="path to a .json/.yaml config written by HCIConfig.save()")
    parser.add_argument("--camera", help="camera index or video file/URL")
    parser.add_argument("--no-hud", action="store_true", help="run without the preview window")
    parser.add_argument("--no-mouse", action="store_true", help="do not control the OS cursor")
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return _doctor()

    from .engine import HCIEngine

    if args.config:
        cfg = HCIConfig.load(args.config)
    else:
        cfg = HCIConfig.from_profile(args.profile or "default")
    if args.camera is not None:
        cfg.camera.source = int(args.camera) if args.camera.isdigit() else args.camera
    if args.no_mouse:
        cfg.mouse.enabled = False

    try:
        hci = HCIEngine(cfg)
        print("open-ai-hci running. Pinch = left click/drag, sharp head flick = right click. Press 'q' to quit.")
        hci.run(show_hud=not args.no_hud)
    except (RuntimeError, ImportError, OSError) as exc:  # missing camera / display / model / dependency
        print(f"error: {exc}", file=sys.stderr)
        print("Run `python -m open_ai_hci doctor` to diagnose your setup.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
