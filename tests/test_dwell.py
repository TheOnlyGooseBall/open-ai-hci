import pytest
from conftest import make_ctx

from open_ai_hci import DwellConfig, HCIConfig, HCIEngine, OSMouseAction
from open_ai_hci.processors.dwell import DwellClickProcessor
from open_ai_hci.types import CursorState


@pytest.fixture
def dwell(bare_engine):
    proc = bare_engine.add_processor(DwellClickProcessor(DwellConfig(enabled=True, dwell_s=1.0, radius_px=20)))
    log = []
    for name in ("dwell_click", "dwell_progress", "dwell_cancel"):
        bare_engine.on(name, log.append)
    return proc, log


def feed(proc, t, x, y, *, active=True, paused=False, status="OPEN"):
    ctx = make_ctx(t=t)
    ctx.cursor = CursorState(x=x, y=y, raw_x=x, raw_y=y, active=active)
    ctx.paused = paused
    ctx.pinch_status = status
    proc.process(ctx)


def kinds(log):
    return [e.name for e in log]


def test_clicks_once_after_the_dwell_time_then_waits_for_movement(dwell):
    proc, log = dwell
    for i in range(0, 40):  # 1.3 s at 30 fps, 1-px jitter
        feed(proc, i / 30, 300 + i % 2, 200)
    clicks = [e for e in log if e.name == "dwell_click"]
    assert len(clicks) == 1 and clicks[0].button == "left" and clicks[0].x == 300
    feed(proc, 2.0, 600, 200)  # moved away: re-arms
    for i in range(40):
        feed(proc, 2.0 + i / 30, 600, 200)
    assert kinds(log).count("dwell_click") == 2


def test_progress_rises_then_cancels_on_movement(dwell):
    proc, log = dwell
    feed(proc, 0.0, 100, 100)
    feed(proc, 0.5, 100, 100)
    feed(proc, 0.6, 400, 100)
    progress = [e.progress for e in log if e.name == "dwell_progress"]
    assert progress == [0.5] and kinds(log)[-1] == "dwell_cancel" and "dwell_click" not in kinds(log)


def test_never_fires_while_pinching_paused_or_hand_lost(dwell):
    proc, log = dwell
    for status in ("HOLDING CLICK", "RIGHT CLICK", "ZOOM", "PAUSED"):
        for i in range(60):
            feed(proc, i / 30, 50, 50, status=status)
    for i in range(60):
        feed(proc, i / 30, 50, 50, paused=True)
    for i in range(60):
        feed(proc, i / 30, 50, 50, active=False)
    assert "dwell_click" not in kinds(log)


def test_pinching_in_the_middle_restarts_the_timer(dwell):
    proc, log = dwell
    feed(proc, 0.0, 10, 10)
    feed(proc, 0.8, 10, 10)
    feed(proc, 0.9, 10, 10, status="HOLDING CLICK")  # a real pinch took over
    feed(proc, 1.2, 10, 10)  # resting again: counts from here, not from t=0
    assert "dwell_click" not in kinds(log)
    feed(proc, 2.3, 10, 10)
    assert kinds(log).count("dwell_click") == 1


def test_disabled_processor_is_inert_and_can_be_enabled_live(bare_engine):
    cfg = DwellConfig(enabled=False, dwell_s=0.5)
    proc = bare_engine.add_processor(DwellClickProcessor(cfg))
    log = []
    bare_engine.on("dwell_click", log.append)
    for i in range(30):
        feed(proc, i / 30, 5, 5)
    assert not log
    cfg.enabled = True
    for i in range(30):
        feed(proc, 2 + i / 30, 5, 5)
    assert len(log) == 1


def test_button_variants_reach_the_mouse(bare_engine, fake_pag):
    bare_engine.add_action(OSMouseAction(pyautogui_module=fake_pag, wheel_unit=1))
    bare_engine.setup()
    bare_engine.emit("dwell_click", x=1, y=2, button="left")
    bare_engine.emit("dwell_click", x=1, y=2, button="right")
    bare_engine.emit("dwell_click", x=1, y=2, button="double")
    assert [(n, k) for n, _a, k in fake_pag.calls] == [
        ("click", {"button": "left"}), ("click", {"button": "right"}), ("doubleClick", {"button": "left"}),
    ]


def test_mouse_ignores_dwell_when_turned_off(bare_engine, fake_pag):
    from open_ai_hci import MouseConfig

    bare_engine.add_action(OSMouseAction(MouseConfig(click_on_dwell=False), pyautogui_module=fake_pag, wheel_unit=1))
    bare_engine.setup()
    bare_engine.emit("dwell_click", x=1, y=2, button="left")
    assert fake_pag.calls == []


def test_default_engine_runs_dwell_end_to_end():
    cfg = HCIConfig()
    cfg.dwell.enabled = True
    assert any(isinstance(p, DwellClickProcessor) for p in HCIEngine(cfg).processors)


def test_dwell_config_validation():
    cfg = HCIConfig()
    cfg.dwell.button = "middle"
    with pytest.raises(ValueError, match="dwell.button"):
        cfg.validate()
    cfg.dwell.button, cfg.dwell.dwell_s = "left", 0
    with pytest.raises(ValueError, match="dwell"):
        cfg.validate()
