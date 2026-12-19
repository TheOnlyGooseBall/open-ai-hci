"""integrations/web/air-draw.html: a real engine and bridge drive the page in headless Chromium."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from open_ai_hci import HandSensor, HCIConfig, HCIEngine, WebSocketBridge
from open_ai_hci._optional import is_available
from tests.conftest import FakeHandBackend

PAGE = Path(__file__).resolve().parent.parent / "integrations" / "web" / "air-draw.html"
FRAME = np.zeros((720, 1280, 3), np.uint8)

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover
    sync_playwright = None


def test_the_page_is_wired_to_the_bridge_protocol():
    html = PAGE.read_text()
    assert '<script src="open-ai-hci.js"></script>' in html
    for token in (
        "HOLDING CLICK",
        "right_click",
        "zoom_in",
        "zoom_out",
        "landmarks[8]",
        "landmarks[4]",
        "127.0.0.1:8765",
        "--websocket --no-mouse",
    ):
        assert token in html, token
    assert "http://" not in html.replace("http://www.w3.org", "")  # nothing is fetched from the internet


def _script():
    """open hand, pinch and draw a diagonal then a horizontal line (two strokes), open again, hand leaves."""
    far = lambda x, y: ((x, y), (x + 120, y))  # noqa: E731  thumb 120 px away: open
    near = lambda x, y: ((x, y), (x + 10, y))  # noqa: E731  thumb 10 px away: pinching
    s = [far(300, 300)] * 3
    s += [near(300 + 12 * i, 300 + 6 * i) for i in range(40)]
    s += [far(780, 540)] * 3
    s += [near(300 + 12 * i, 600) for i in range(30)]
    s += [far(660, 600)] * 3
    return s


@pytest.mark.skipif(sync_playwright is None or not is_available("websockets"), reason="playwright or websockets missing")
def test_pinching_in_front_of_the_camera_draws_strokes_in_the_browser(tmp_path):
    cfg = HCIConfig()
    cfg.screen.width, cfg.screen.height = 1280, 720
    cfg.mouse.enabled = False
    engine = HCIEngine(
        cfg,
        sensors=[HandSensor(backend=FakeHandBackend(_script() + [None] * 400))],
        actions=[WebSocketBridge(port=0, stream_landmarks=True, max_stream_hz=None)],
        raise_errors=True,
    )
    engine.setup()
    try:
        port = engine.get(WebSocketBridge).port
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1200, "height": 900})
                errors: list[str] = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"{PAGE.as_uri()}?url=ws://127.0.0.1:{port}&autoconnect=1")
                page.wait_for_function("window.airDraw.state.connected", timeout=10000)

                n = len(_script())
                counts = []
                for _ in range(n):
                    engine.process_frame(FRAME)
                    time.sleep(0.02)
                    counts.append(page.evaluate("window.airDraw.state.strokes.length"))
                page.wait_for_timeout(200)
                state = page.evaluate(
                    "({n: window.airDraw.state.strokes.length, pts: window.airDraw.state.strokes.map(s => s.points.length),"
                    " first: window.airDraw.state.strokes[0].points[0], last: window.airDraw.state.strokes[0].points.slice(-1)[0],"
                    " second: window.airDraw.state.strokes[1].points[0]})"
                )
                assert not errors, errors
                assert state["n"] == 2, state
                assert all(c > 10 for c in state["pts"]), state
                # pinch point = midpoint of thumb and index: (300+5, 300) of 1280x720 maps onto the 1280x720 canvas
                assert abs(state["first"][0] - 305) < 60 and abs(state["first"][1] - 300) < 60, state
                assert state["last"][0] > state["first"][0] + 200, state  # it travelled right
                assert state["second"][1] > 550, state  # second stroke is the lower one
                page.screenshot(path=str(tmp_path / "air-draw.png"))

                # undo (button) removes the last stroke, clear removes the rest
                page.click("#undo")
                assert page.evaluate("window.airDraw.state.strokes.length") == 1
                page.click("#clear")
                assert page.evaluate("window.airDraw.state.strokes.length") == 0

                # the mouse works too when no hand is in view
                page.wait_for_timeout(900)  # the camera went quiet, so the page hands control back to the mouse
                box = page.locator("#cv").bounding_box()
                page.mouse.move(box["x"] + 100, box["y"] + 100)
                page.mouse.down()
                page.mouse.move(box["x"] + 300, box["y"] + 200, steps=8)
                page.mouse.up()
                assert page.evaluate("window.airDraw.state.strokes.length") == 1
            finally:
                browser.close()
    finally:
        engine.close()
    assert (tmp_path / "air-draw.png").stat().st_size > 5000
