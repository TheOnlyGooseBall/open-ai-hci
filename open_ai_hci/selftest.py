"""``open-ai-hci selftest``: prove the installation works end to end (v0.4).

Without arguments it needs **no camera, no display and no network**: synthetic hand frames go through the real
sensor -> processor -> action pipeline and the checks confirm that clicks, dwell clicks, the audit log, the WebSocket
token and the plugin system behave. Add ``--hardware`` to also open the real camera and load the real MediaPipe models
(what ``doctor`` cannot tell you): it grabs frames, looks for a hand, and reports the per-frame latency.

    open-ai-hci selftest
    open-ai-hci selftest --hardware --camera 0

Exit code 0 = everything passed, 1 = something failed (the failing line says why).
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._optional import is_available
from ._version import __version__

__all__ = ["Result", "run_selftest", "main"]

BLANK = np.zeros((720, 1280, 3), dtype=np.uint8)
OPEN = ((640, 360), (640, 460))  # fingertips 100 px apart: no pinch
PINCH = ((640, 360), (644, 400))  # ~40 px apart: pinch


@dataclass
class Result:
    name: str
    ok: bool
    detail: str = ""
    skipped: bool = False
    seconds: float = 0.0


class _FakePyAutoGUI:
    """Records what the mouse action would do; touches nothing on the real computer."""

    class FailSafeException(Exception):
        pass

    FAILSAFE = False
    PAUSE = 0.0

    def __init__(self) -> None:
        self.calls: list[str] = []

    def size(self) -> tuple[int, int]:
        return (1920, 1080)

    def __getattr__(self, name: str) -> Callable[..., None]:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append(name)


class _ScriptedHands:
    """A hand backend that replays ``(index_px, thumb_px)`` pairs, then reports no hand."""

    def __init__(self, script: Sequence[tuple[tuple[float, float], tuple[float, float]] | None]) -> None:
        self.script = list(script)

    def detect(self, rgb: np.ndarray, ts_ms: int):  # noqa: ANN201
        from .sensors._mediapipe import RawHand

        item = self.script.pop(0) if self.script else None
        if item is None:
            return []
        (ix, iy), (tx, ty) = item
        h, w = rgb.shape[:2]
        lm = np.full((21, 3), 0.5)
        lm[0], lm[9] = (0.5, 0.9, 0.0), (0.5, 0.6, 0.0)
        lm[8] = ((ix + 0.5) / w, (iy + 0.5) / h, 0.0)
        lm[4] = ((tx + 0.5) / w, (ty + 0.5) / h, 0.0)
        lm[12] = (0.95, 0.05, 0.0)  # middle fingertip parked away: no right-click pinch
        return [RawHand("Right", 0.99, lm)]

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------- checks
def check_config() -> str:
    from .config import PROFILES, HCIConfig

    for name in PROFILES:
        HCIConfig.from_profile(name).validate()
    cfg = HCIConfig()
    cfg.hand.pinch_threshold_px = 51
    with tempfile.TemporaryDirectory() as d:
        path = cfg.save(Path(d) / "cfg.json")
        assert HCIConfig.load(path).to_dict() == cfg.to_dict(), "JSON round trip changed the configuration"
    return f"{len(PROFILES)} profiles valid, save/load round trip exact"


def check_pipeline() -> str:
    from .actions.os_mouse import OSMouseAction
    from .config import HCIConfig
    from .engine import HCIEngine
    from .sensors.hand_sensor import HandSensor

    cfg = HCIConfig()
    cfg.screen.width, cfg.screen.height = 1920, 1080
    pag = _FakePyAutoGUI()
    engine = HCIEngine(
        cfg, sensors=[HandSensor(backend=_ScriptedHands([OPEN, OPEN, PINCH, PINCH, OPEN, OPEN, None]))],
        actions=[OSMouseAction(pyautogui_module=pag, wheel_unit=1)], raise_errors=True,
    )
    seen: list[str] = []
    engine.on("*", lambda e: seen.append(e.name))
    with engine:
        for _ in range(7):
            engine.process_frame(BLANK)
    for needed in ("hand_detected", "cursor_move", "pinch_start", "pinch_end", "hand_lost"):
        assert needed in seen, f"event {needed!r} never fired (saw {sorted(set(seen))})"
    for needed in ("moveTo", "mouseDown", "mouseUp"):
        assert needed in pag.calls, f"mouse call {needed!r} never happened (saw {sorted(set(pag.calls))})"
    assert pag.calls.index("mouseDown") < pag.calls.index("mouseUp"), "button released before it was pressed"
    return f"{len(seen)} events, mouse calls: {', '.join(dict.fromkeys(pag.calls))}"


def check_dwell() -> str:
    from .config import DwellConfig
    from .engine import HCIEngine
    from .processors.dwell import DwellClickProcessor
    from .types import CursorState, FrameContext

    engine = HCIEngine(sensors=[], processors=[], actions=[], raise_errors=True)
    proc = engine.add_processor(DwellClickProcessor(DwellConfig(enabled=True, dwell_s=1.0, radius_px=20)))
    clicks: list[object] = []
    engine.on("dwell_click", clicks.append)

    def frame(t: float, x: float, y: float) -> None:
        ctx = FrameContext(frame=BLANK, rgb=BLANK, width=1280, height=720, frame_index=int(t * 30), timestamp=t)
        ctx.cursor = CursorState(x=x, y=y, raw_x=x, raw_y=y)
        proc.process(ctx)

    for i in range(40):  # 1.3 s of holding still (with 2 px of jitter)
        frame(i / 30, 500 + (i % 2) * 2, 400)
    assert len(clicks) == 1, f"expected exactly one dwell click while resting, got {len(clicks)}"
    frame(2.0, 900, 400)  # leave the radius, rest again
    for i in range(40):
        frame(2.0 + i / 30, 900, 400)
    assert len(clicks) == 2, "no second click after moving elsewhere"
    return "one click per rest, none while still resting"


def check_audit() -> str:
    from .actions.audit_log import AuditLog
    from .engine import HCIEngine

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "audit.jsonl"
        engine = HCIEngine(sensors=[], processors=[], actions=[AuditLog(path)], raise_errors=True)
        with engine:
            engine.emit("right_click", x=1, y=2)
            engine.emit("cursor_move", x=1, y=2)  # high-rate: must never be logged
            engine.emit("intent", intent="hotkey", args={"keys": "ctrl+s"}, origin="llm")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    names = [r["event"] for r in rows]
    assert names == ["right_click", "intent"], f"unexpected audit entries: {names}"
    return f"{len(rows)} entries, cursor movement correctly not logged"


def check_websocket_token() -> str:
    from .actions.websocket_bridge import WebSocketBridge
    from .engine import HCIEngine

    engine = HCIEngine(sensors=[], processors=[], actions=[WebSocketBridge(port=0, token="selftest-secret")], raise_errors=True)
    from websockets.sync.client import connect

    with engine:
        bridge = engine.actions[0]
        with connect(f"{bridge.url}/?token=selftest-secret", open_timeout=5) as ws:
            assert json.loads(ws.recv(timeout=5))["type"] == "hello", "valid token was not welcomed"
        with connect(bridge.url, open_timeout=5) as ws:
            ws.send(json.dumps({"type": "auth", "token": "wrong"}))
            try:
                ws.recv(timeout=5)
            except Exception:
                pass
            else:
                raise AssertionError("a client with the wrong token received data")
    return "valid token accepted, wrong token refused"


def check_plugins() -> str:
    from . import plugins

    found = plugins.discover()
    return f"{len(found)} installed plugin(s)" + (": " + ", ".join(p.name for p in found) if found else " (none, which is fine)")


# ---------------------------------------------------------------------------------------------------- hardware
def check_camera(camera: int | str = 0) -> str:
    import cv2

    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera {camera!r}: close other apps using it, check OS camera permission")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("the camera opened but returned no frame")
        h, w = frame.shape[:2]
        return f"{w}x{h} frame received from camera {camera!r}"
    finally:
        cap.release()


def check_real_tracking(camera: int | str = 0, frames: int = 60) -> str:
    """Real camera -> real MediaPipe hand + face sensors; reports whether a hand was seen and the latency."""
    import cv2

    from .config import HCIConfig
    from .engine import HCIEngine
    from .sensors.face_sensor import FaceSensor
    from .sensors.hand_sensor import HandSensor

    cfg = HCIConfig()
    cfg.mouse.enabled = False
    engine = HCIEngine(cfg, sensors=[HandSensor(), FaceSensor()], actions=[], raise_errors=True)
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera {camera!r}")
        with engine:  # downloads / loads the MediaPipe models on first use
            hands = faces = 0
            times: list[float] = []
            for _ in range(frames):
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                ctx = engine.process_frame(frame)
                times.append((time.perf_counter() - t0) * 1000)
                hands += bool(ctx.hands)
                faces += bool(ctx.faces)
        if not times:
            raise RuntimeError("no frames could be processed")
        p50, p95 = float(np.percentile(times, 50)), float(np.percentile(times, 95))
        return (f"{len(times)} frames: median {p50:.1f} ms, p95 {p95:.1f} ms; hand seen in {hands}, face seen in {faces} "
                f"(hold your hand up to the camera for the hand count to rise)")
    finally:
        cap.release()


# ---------------------------------------------------------------------------------------------------- runner
def run_selftest(*, hardware: bool = False, camera: int | str = 0, out: Callable[[str], None] = print) -> list[Result]:
    """Run the checks, print one line each and return the results."""
    checks: list[tuple[str, Callable[[], str], str | None]] = [
        ("configuration", check_config, None),
        ("pipeline (synthetic hand)", check_pipeline, None),
        ("dwell click", check_dwell, None),
        ("audit log", check_audit, None),
        ("websocket token", check_websocket_token, "websockets" if not is_available("websockets") else None),
        ("plugins", check_plugins, None),
    ]
    if hardware:
        checks += [
            ("camera", lambda: check_camera(camera), None),
            ("real tracking", lambda: check_real_tracking(camera), None),
        ]
    out(f"open-ai-hci {__version__} selftest" + (" (with hardware)" if hardware else " (no hardware needed)"))
    results: list[Result] = []
    for name, fn, missing in checks:
        if missing is not None:
            res = Result(name, True, f"skipped: pip install \"open-ai-hci[ai]\" to test it (needs {missing})", skipped=True)
        else:
            t0 = time.perf_counter()
            try:
                res = Result(name, True, fn())
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}".splitlines()[0]
                tail = traceback.format_exc().strip().splitlines()[-3:-1]
                res = Result(name, False, msg + (" | " + " ".join(s.strip() for s in tail) if tail else ""))
            res.seconds = time.perf_counter() - t0
        results.append(res)
        mark = "--" if res.skipped else ("ok" if res.ok else "!!")
        out(f"  [{mark}] {name:<26} {res.detail}")
    failed = [r for r in results if not r.ok]
    passed = sum(1 for r in results if r.ok and not r.skipped)
    out(f"{passed} passed, {len(failed)} failed, {sum(r.skipped for r in results)} skipped")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="open-ai-hci selftest", description="End-to-end self test (no camera needed by default).")
    parser.add_argument("--hardware", action="store_true", help="also open the real camera and load the real MediaPipe models")
    parser.add_argument("--camera", default="0", help="camera index or video file for --hardware (default 0)")
    args = parser.parse_args(argv)
    cam: int | str = int(args.camera) if str(args.camera).isdigit() else args.camera
    results = run_selftest(hardware=args.hardware, camera=cam)
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
