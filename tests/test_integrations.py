"""The Unity / browser integrations: files, protocol strings and a real browser-client round trip through Node."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from open_ai_hci import HandSensor, HCIConfig, HCIEngine, ObjectSensor, WebSocketBridge
from open_ai_hci._optional import is_available
from open_ai_hci.config import ObjectConfig
from open_ai_hci.sensors._mediapipe import RawObject
from tests.conftest import FakeHandBackend

ROOT = Path(__file__).resolve().parent.parent
UNITY = ROOT / "integrations" / "unity" / "OpenAIHCIReceiver.cs"
JS = ROOT / "integrations" / "web" / "open-ai-hci.js"
DEMO = ROOT / "integrations" / "web" / "demo.html"


def test_files_exist_and_speak_the_bridge_protocol():
    for path in (UNITY, JS, DEMO):
        assert path.is_file(), path
    cs, js, html = UNITY.read_text(), JS.read_text(), DEMO.read_text()
    for token in ('"hello"', '"event"', '"frame"', "subscribe", "ClientWebSocket", "ConcurrentQueue", "class OpenAIHCIReceiver", "FrameReceived", "EventReceived"):
        assert token in cs, token
    assert 'auth' in cs and "accessToken" in cs and '"auth"' in js and "options.token" in js  # v0.4 bridge token
    for token in ('"hello"', '"frame"', '"event"', "subscribe", "ping", "drawFrame", "HAND_CONNECTIONS", "POSE_CONNECTIONS"):
        assert token in js, token
    assert '<script src="open-ai-hci.js"></script>' in html and "<canvas" in html and "OpenAIHCI.drawFrame" in html
    assert "127.0.0.1:8765" in html and "127.0.0.1:8765" in cs and "127.0.0.1:8765" in js


def test_csharp_is_structurally_balanced():
    code = re.sub(r'"(\\.|[^"\\])*"|\'(\\.|[^\'\\])*\'|//[^\n]*', "", UNITY.read_text())
    for open_c, close_c in ("{}", "()", "[]"):
        assert code.count(open_c) == code.count(close_c), (open_c, close_c)


def test_the_protocol_the_clients_expect_matches_the_python_bridge():
    from open_ai_hci.actions.websocket_bridge import DEFAULT_EVENTS

    for name in ("zoom", "zoom_in", "zoom_out", "left_hand_pinch_start", "right_hand_pinch_start", "objects_detected", "app_changed"):
        assert name in DEFAULT_EVENTS


node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_javascript_has_valid_syntax():
    subprocess.run([node, "--check", str(JS)], check=True, capture_output=True, timeout=20)


NODE_SCRIPT = r"""
const OpenAIHCI = require(process.argv[2]);
const out = { events: [], frame: null, hello: null, draws: 0, texts: [] };
const stub = new Proxy({}, { get: (t, k) => (k in t ? t[k] : (...a) => { out.draws++; if (k === "strokeText") out.texts.push(a[0]); }), set: (t, k, v) => { t[k] = v; return true; } });
const hci = new OpenAIHCI(process.argv[3], { reconnect: false });
hci.on("zoom", (d) => out.events.push(d));
hci.on("left_hand_pinch_start", (d) => out.events.push(d));
hci.onFrame((f) => {
  if (!out.frame && f.objects && f.hands.length) {
    out.frame = f;
    OpenAIHCI.drawFrame(stub, f, 640, 360, {});
    console.log(JSON.stringify(out)); hci.close(); process.exit(0);
  }
});
hci.onStatus((s) => { if (s === "connected") console.log("CONNECTED"); });
hci.connect();
setTimeout(() => { console.log(JSON.stringify(Object.assign(out, { timeout: true, hello: hci.hello }))); process.exit(2); }, 15000);
"""


@pytest.mark.skipif(node is None or not is_available("websockets"), reason="node or websockets missing")
def test_the_browser_client_receives_events_and_frames_from_the_bridge(tmp_path):
    script = tmp_path / "client.js"
    script.write_text(NODE_SCRIPT)
    version = subprocess.run([node, "-e", "console.log(typeof WebSocket)"], capture_output=True, text=True, timeout=20).stdout.strip()
    if version != "function":
        pytest.skip("this Node has no global WebSocket (needs Node >= 22)")

    class Objects:
        def detect(self, rgb, ts_ms):
            return [RawObject("cup", 0.87, (10, 20, 30, 40))]

        def close(self):
            pass

    cfg = HCIConfig()
    cfg.screen.width, cfg.screen.height = 1920, 1080
    cfg.mouse.enabled = False
    engine = HCIEngine(
        cfg,
        sensors=[HandSensor(backend=FakeHandBackend([((640, 360), (640, 460))] * 400)), ObjectSensor(ObjectConfig(enabled=True, every_n_frames=1), backend=Objects())],
        actions=[WebSocketBridge(port=0, stream_landmarks=True, max_stream_hz=None)],
        raise_errors=True,
    )
    engine.setup()
    proc = None
    try:
        bridge = engine.get(WebSocketBridge)
        proc = subprocess.Popen([node, str(script), str(JS), f"ws://127.0.0.1:{bridge.port}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdout.readline().strip() == "CONNECTED"
        for _ in range(100):  # keep feeding frames until the client has seen one with a hand and an object
            engine.bus.emit("zoom", steps=2, scale=1.25, x=1, y=2)
            engine.process_frame(np.zeros((720, 1280, 3), np.uint8))
            if proc.poll() is not None:
                break
            import time

            time.sleep(0.03)
        stdout, stderr = proc.communicate(timeout=20)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        engine.close()
    assert proc.returncode == 0, (stdout, stderr)
    result = json.loads(stdout.strip().splitlines()[-1])
    zoom = result["events"][0]
    assert zoom["name"] == "zoom" and zoom["steps"] == 2 and zoom["scale"] == 1.25
    frame = result["frame"]
    assert frame["objects"][0]["label"] == "cup" and frame["objects"][0]["bbox"] == [10, 20, 30, 40]
    assert len(frame["hands"][0]["landmarks"]) == 21
    assert result["draws"] > 50 and "RIGHT" in result["texts"] and any(t.startswith("cup 87%") for t in result["texts"])


TOKEN_SCRIPT = r"""
const OpenAIHCI = require(process.argv[2]);
const hci = new OpenAIHCI(process.argv[3], { reconnect: false, token: process.argv[4], events: ["blink"] });
hci.on("blink", (d) => { console.log("BLINK " + d.ear); hci.close(); process.exit(0); });
hci.onStatus((s) => { if (s === "connected") console.log("CONNECTED"); });
hci.connect();
setTimeout(() => { console.log("TIMEOUT"); process.exit(2); }, 12000);
"""


@pytest.mark.skipif(node is None or not is_available("websockets"), reason="node or websockets missing")
@pytest.mark.parametrize("token,expect_ok", [("right-token", True), ("wrong-token", False)])
def test_the_browser_client_authenticates_against_a_token_protected_bridge(tmp_path, token, expect_ok):
    import time

    script = tmp_path / "client.js"
    script.write_text(TOKEN_SCRIPT)
    version = subprocess.run([node, "-e", "console.log(typeof WebSocket)"], capture_output=True, text=True, timeout=20).stdout.strip()
    if version != "function":
        pytest.skip("this Node has no global WebSocket (needs Node >= 22)")
    engine = HCIEngine(sensors=[], processors=[], actions=[WebSocketBridge(port=0, token="right-token", events=["blink"])], raise_errors=True)
    engine.setup()
    proc = None
    try:
        bridge = engine.get(WebSocketBridge)
        proc = subprocess.Popen([node, str(script), str(JS), f"ws://127.0.0.1:{bridge.port}", token], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        proc.stdout.readline()  # CONNECTED (the socket opens either way; the bridge decides afterwards)
        deadline = time.time() + 12
        while proc.poll() is None and time.time() < deadline:
            engine.bus.emit("blink", ear=0.25)
            time.sleep(0.05)
            if not expect_ok and time.time() > deadline - 9.5:
                break  # long enough to prove nothing arrives
        if proc.poll() is None:
            proc.kill()
        stdout, _ = proc.communicate(timeout=20)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        engine.close()
    if expect_ok:
        assert "BLINK 0.25" in stdout
    else:
        assert "BLINK" not in stdout
