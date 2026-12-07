import contextlib
import json

import pytest

from open_ai_hci import HCIConfig, HCIEngine, WebSocketBridge, WebSocketConfig
from open_ai_hci._optional import is_available
from open_ai_hci.actions.audit_log import AuditLog

pytestmark = pytest.mark.skipif(not is_available("websockets"), reason="websockets not installed")

TOKEN = "s3cret-token"


def connect(url, **kw):
    from websockets.sync.client import connect as c

    return c(url, open_timeout=5, **kw)


@contextlib.contextmanager
def running(bridge, *extra):
    e = HCIEngine(sensors=[], processors=[], actions=[bridge, *extra], raise_errors=True)
    with e:
        yield e


def test_query_token_is_accepted(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, token=TOKEN, events=["blink"])
    with running(bridge) as e:
        with connect(f"{bridge.url}/?token={TOKEN}") as ws:
            assert json.loads(ws.recv(timeout=5))["type"] == "hello"
            e.emit("blink", ear=0.1)
            assert json.loads(ws.recv(timeout=5))["name"] == "blink"


def test_first_message_auth_is_accepted_and_hello_comes_after(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, token=TOKEN)
    with running(bridge), connect(bridge.url) as ws:
        with pytest.raises(TimeoutError):
            ws.recv(timeout=0.4)  # nothing, not even hello, before authenticating
        ws.send(json.dumps({"type": "auth", "token": TOKEN}))
        assert json.loads(ws.recv(timeout=5))["type"] == "hello"


@pytest.mark.parametrize("attempt", ["wrong_query", "wrong_message", "no_auth_message", "garbage", "bytes"])
def test_bad_credentials_get_nothing_and_are_disconnected(monkeypatch, attempt):
    from websockets.exceptions import ConnectionClosed

    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, token=TOKEN, events=["blink"])
    bridge.AUTH_TIMEOUT_S = 0.5
    with running(bridge) as e:
        url = f"{bridge.url}/?token=nope" if attempt == "wrong_query" else bridge.url  # port is known only once running
        with connect(url) as ws:
            if attempt in ("wrong_query", "wrong_message"):
                ws.send(json.dumps({"type": "auth", "token": "nope"}))
            elif attempt == "no_auth_message":
                ws.send(json.dumps({"type": "subscribe", "events": ["*"]}))  # anything but auth
            elif attempt == "garbage":
                ws.send("not json")
            else:
                ws.send(b"\x00\x01")
            e.emit("blink", ear=0.1)
            with pytest.raises(ConnectionClosed) as info:
                ws.recv(timeout=5)  # closed, never a hello or an event
            assert info.value.rcvd is not None and info.value.rcvd.code == 1008
        assert bridge.client_count == 0


def test_silent_client_is_dropped_after_the_timeout(monkeypatch):
    from websockets.exceptions import ConnectionClosed

    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, token=TOKEN)
    bridge.AUTH_TIMEOUT_S = 0.3
    with running(bridge), connect(bridge.url) as ws, pytest.raises(ConnectionClosed):
        ws.recv(timeout=5)


def test_no_token_means_open_on_loopback(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0)
    with running(bridge), connect(bridge.url) as ws:
        assert json.loads(ws.recv(timeout=5))["type"] == "hello"


def test_token_from_environment(monkeypatch):
    monkeypatch.setenv("OPEN_AI_HCI_WS_TOKEN", "from-env")
    bridge = WebSocketBridge(port=0)
    assert bridge.token == "from-env"
    with running(bridge), connect(f"{bridge.url}/?token=from-env") as ws:
        assert json.loads(ws.recv(timeout=5))["type"] == "hello"


def test_non_loopback_host_requires_a_token(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    e = HCIEngine(sensors=[], processors=[], actions=[WebSocketBridge("0.0.0.0", 0)])
    with pytest.raises(ValueError, match="without a token"):
        e.setup()
    ok = HCIEngine(sensors=[], processors=[], actions=[WebSocketBridge("0.0.0.0", 0, token="x")])
    with ok:
        assert ok.actions[0].client_count == 0


def test_config_validation_requires_token_off_loopback(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    cfg = HCIConfig(websocket=WebSocketConfig(enabled=True, host="192.168.1.5"))
    with pytest.raises(ValueError, match="websocket.token"):
        cfg.validate()
    cfg.websocket.token = "x"
    cfg.validate()
    HCIConfig(websocket=WebSocketConfig(enabled=True, host="localhost")).validate()
    HCIConfig(websocket=WebSocketConfig(enabled=True, host="::1")).validate()
    HCIConfig(websocket=WebSocketConfig(enabled=False, host="0.0.0.0")).validate()  # disabled: nothing listens
    monkeypatch.setenv("OPEN_AI_HCI_WS_TOKEN", "e")
    HCIConfig(websocket=WebSocketConfig(enabled=True, host="10.0.0.2")).validate()


def test_origin_allow_list(monkeypatch):
    from websockets.exceptions import InvalidStatus

    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, allowed_origins=["http://localhost:8000/"])
    with running(bridge):
        with connect(bridge.url, origin="http://localhost:8000") as ws:
            assert json.loads(ws.recv(timeout=5))["type"] == "hello"
        with pytest.raises(InvalidStatus) as info:
            connect(bridge.url, origin="http://evil.example")
        assert info.value.response.status_code == 403
        with connect(bridge.url) as ws:  # a native client sends no Origin header
            assert json.loads(ws.recv(timeout=5))["type"] == "hello"


def test_bridge_security_events_reach_the_audit_log(monkeypatch, tmp_path):
    from websockets.exceptions import ConnectionClosed

    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    path = tmp_path / "audit.jsonl"
    bridge = WebSocketBridge(port=0, token=TOKEN, allowed_origins=["http://ok.example"])
    with running(bridge, AuditLog(path)):
        with connect(f"{bridge.url}/?token={TOKEN}", origin="http://ok.example") as ws:
            ws.recv(timeout=5)
        with connect(bridge.url) as ws:
            ws.send(json.dumps({"type": "auth", "token": "bad"}))
            with pytest.raises(ConnectionClosed):
                ws.recv(timeout=5)
        with pytest.raises(Exception):  # noqa: B017 - InvalidStatus
            connect(bridge.url, origin="http://evil.example")
        import time

        time.sleep(0.2)  # let the server loop finish its bookkeeping
    events = [json.loads(line)["event"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert {"ws_client_connected", "ws_client_disconnected", "ws_auth_failed", "ws_origin_rejected"} <= set(events)
    assert TOKEN not in path.read_text(encoding="utf-8") and "bad" not in path.read_text(encoding="utf-8").replace("bad_", "")


def test_token_is_not_leaked_in_hello(monkeypatch):
    monkeypatch.delenv("OPEN_AI_HCI_WS_TOKEN", raising=False)
    bridge = WebSocketBridge(port=0, token=TOKEN)
    with running(bridge), connect(f"{bridge.url}/?token={TOKEN}") as ws:
        assert TOKEN not in ws.recv(timeout=5)
