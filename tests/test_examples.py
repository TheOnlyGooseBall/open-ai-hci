"""The shipped examples must import cleanly and do what their docstrings say."""
import importlib.util
import threading
import time
from pathlib import Path

import pytest

from open_ai_hci import WebSocketBridge
from open_ai_hci._optional import is_available

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), EXAMPLES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_01_spells_out_the_prototype_thresholds():
    cfg = load("01_mouse_hud_demo.py").config
    assert (cfg.camera.width, cfg.camera.height, cfg.camera.frame_skip) == (1280, 720, 2)
    assert (cfg.smoothing.kind, cfg.smoothing.alpha) == ("ema", 0.20)
    assert cfg.hand.pinch_threshold_px == 45
    assert (cfg.face.flick_threshold_px, cfg.face.flick_cooldown_s) == (28, 1.2)
    assert cfg.mouse.failsafe is True
    cfg.validate()


def test_example_02_wires_callbacks_and_hotkeys():
    hci = load("02_custom_callbacks.py").hci
    for name in ("pinch_start", "pinch_end", "drag_end", "head_flick", "celebrate", "hand_detected", "hand_lost"):
        assert hci.bus.has_subscribers(name), name
    assert hci.actions[0].name == "os_keyboard" and hci.actions[0].dry_run is True
    assert not any(a.name == "os_mouse" for a in hci.actions)  # the demo never touches the real cursor
    got = []
    hci.on("celebrate", got.append)
    hci.emit("head_flick", direction="left", dx=-40.0, dy=0.0, x=1, y=1)
    assert got and got[0].reason == "flick"


@pytest.mark.skipif(not is_available("websockets"), reason="websockets not installed")
def test_example_03_client_receives_what_the_bridge_sends(bare_engine, capsys):
    example = load("03_websocket_stream.py")
    bridge = bare_engine.add_action(WebSocketBridge(port=0))
    bare_engine.setup()
    client = threading.Thread(target=lambda: _quiet(example.run_client, bridge.url), daemon=True)
    client.start()
    try:
        deadline = time.monotonic() + 5
        seen = ""
        while "pinch_start" not in seen and time.monotonic() < deadline:
            bare_engine.emit("pinch_start", x=1.0, y=2.0, distance=3.0, handedness="Right")
            time.sleep(0.05)
            seen += capsys.readouterr().out
        assert "connected;" in seen and "pinch_start" in seen
    finally:
        bare_engine.close()
        client.join(5)


def _quiet(fn, *args):
    try:
        fn(*args)
    except Exception:  # connection closed by the server shutting down
        pass
