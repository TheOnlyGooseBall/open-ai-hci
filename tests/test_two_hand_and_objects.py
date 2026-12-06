"""v0.3: two-hand gestures, left / right hand events, zoom, two-fist pause, object + pose sensors, live sensor sync."""
from __future__ import annotations

import threading

import numpy as np
import pytest
from conftest import W, make_ctx, make_fist, make_hand, names

from open_ai_hci import HandConfig, HCIConfig, HCIEngine, ObjectConfig, PoseConfig
from open_ai_hci.actions.os_mouse import OSMouseAction
from open_ai_hci.processors.gesture_rules import ConfirmToggle, GestureRulesProcessor, ZoomTracker
from open_ai_hci.sensors import HandSensor, ObjectSensor, PoseSensor
from open_ai_hci.sensors._mediapipe import RawHand, RawObject
from open_ai_hci.types import CursorState


# ------------------------------------------------------------------ pure helpers
def test_zoom_tracker_accumulates_fractions_and_reports_scale():
    z = ZoomTracker(px_per_step=60)
    z.start(200)
    assert z.update(230) == (pytest.approx(1.15), 0)  # half a step so far
    scale, steps = z.update(260)
    assert steps == 1 and scale == pytest.approx(1.3)
    assert z.update(140)[1] == -2  # hands moving together: whole steps, negative
    z.reset()
    z.start(100)
    assert z.update(100) == (1.0, 0)


def test_confirm_toggle_fires_once_per_hold():
    t = ConfirmToggle(frames=3)
    assert [t.update(True) for _ in range(5)] == [False, False, True, False, False]
    assert t.held
    assert t.update(False) is False and not t.held
    assert [t.update(True) for _ in range(3)] == [False, False, True]
    t.frames = 1
    t.reset()
    assert t.update(True) is True


# ------------------------------------------------------------------ gesture processor
def pair(left=(400, 300, 20), right=(800, 300, 20)):
    """A Right (index 0) and Left hand; each tuple is ``(x, y, thumb-to-index gap)``."""
    r = make_hand((right[0], right[1]), (right[0], right[1] + right[2]), handedness="Right")
    lf = make_hand((left[0], left[1]), (left[0], left[1] + left[2]), handedness="Left")
    return [r, lf]


def fists():
    return [make_fist("Right"), make_fist("Left")]


@pytest.fixture
def two(bare_engine):
    bare_engine.config.hand = HandConfig(two_hand_enabled=True, two_hand_click_delay_s=0.0)
    proc = GestureRulesProcessor()
    bare_engine.add_processor(proc)
    proc.setup()
    events = []
    bare_engine.on("*", events.append)
    return bare_engine, proc, events


def feed(proc, frames, t0=0.0, dt=0.05):
    out = []
    for i, hands in enumerate(frames):
        ctx = make_ctx(hands=hands, t=t0 + i * dt, frame_index=i + 1, cursor=CursorState(100, 100, 100, 100, True))
        proc.process(ctx)
        out.append(ctx)
    return out


def test_per_hand_pinch_events_and_left_alias(two):
    _, proc, events = two
    feed(proc, [
        pair(left=(400, 300, 100), right=(800, 300, 100)),
        pair(left=(400, 300, 20), right=(800, 300, 100)),   # left pinches
        pair(left=(400, 300, 100), right=(800, 300, 20)),   # left opens, right pinches
        [],                                                 # right hand lost while pinching
    ])
    got = names(events)
    assert got.count("left_hand_pinch_start") == 1 and got.count("left_pinch_start") == 1
    assert got.count("left_hand_pinch_end") == 1 and got.count("left_pinch_end") == 1
    assert got.count("right_hand_pinch_start") == 1 and got.count("right_hand_pinch_end") == 1
    assert "right_pinch_start" not in got  # that name belongs to the middle-finger right-click pinch
    start = next(e for e in events if e.name == "left_hand_pinch_start")
    assert start.hand == "Left" and start.distance == pytest.approx(20)
    end = next(e for e in events if e.name == "right_hand_pinch_end")
    assert end.reason == "hand_lost"


def test_zoom_cycle_scale_steps_and_end(two):
    _, proc, events = two
    feed(proc, [
        pair(),                                               # open hands
        pair(),                                               # both pinch, 400 px apart: zoom_start
        pair(left=(340, 300, 20), right=(860, 300, 20)),      # +120 px apart: two steps in
        pair(left=(400, 300, 20), right=(800, 300, 20)),      # back by 120: two steps out
        pair(left=(400, 300, 100), right=(800, 300, 20)),     # one hand opens: zoom_end
    ])
    # frame 0 is already pinched (20 px), so zoom starts on the first frame
    got = names(events)
    assert got.count("zoom_start") == 1 and got.count("zoom_end") == 1
    ins = [e for e in events if e.name == "zoom_in"]
    outs = [e for e in events if e.name == "zoom_out"]
    assert [e.steps for e in ins] == [2] and ins[0].scale == pytest.approx(520 / 400)
    assert [e.steps for e in outs] == [2]
    assert next(e for e in events if e.name == "zoom_end").reason == "released"
    zoom = [e for e in events if e.name == "zoom"]
    assert len(zoom) == 3 and zoom[0].x == pytest.approx(600, abs=1)


def test_zoom_replaces_the_single_hand_click(two):
    _, proc, events = two
    ctxs = feed(proc, [pair(), pair(), pair()])
    assert "pinch_start" not in names(events)
    assert ctxs[-1].pinch_status == "ZOOM"


def test_zoom_ends_when_a_hand_leaves(two):
    _, proc, events = two
    feed(proc, [pair(), pair(), pair()[:1]])
    assert next(e for e in events if e.name == "zoom_end").reason == "hand_lost"


def test_two_fists_pause_and_resume_immediately(two):
    _, proc, events = two
    ctxs = feed(proc, [fists(), fists()])  # two frames, ~50 ms: no 1 s hold needed
    pause = next(e for e in events if e.name == "control_paused")
    assert pause.via == "two_fists" and ctxs[-1].paused
    feed(proc, [pair(left=(400, 300, 100), right=(800, 300, 100))], t0=1.0)  # hands open
    feed(proc, [fists(), fists()], t0=1.2)
    resume = next(e for e in events if e.name == "control_resumed")
    assert resume.via == "two_fists"


def test_two_fists_for_one_frame_do_nothing(two):
    _, proc, events = two
    feed(proc, [fists(), pair(left=(400, 300, 100), right=(800, 300, 100))])
    assert "control_paused" not in names(events)


def test_two_fist_pause_can_be_switched_off(bare_engine):
    bare_engine.config.hand = HandConfig(two_hand_enabled=True, two_fist_pause=False)
    proc = GestureRulesProcessor()
    bare_engine.add_processor(proc)
    proc.setup()
    events = []
    bare_engine.on("*", events.append)
    feed(proc, [fists(), fists(), fists()])
    assert "control_paused" not in names(events)


def test_two_hand_features_are_off_by_default(bare_engine):
    proc = GestureRulesProcessor()
    bare_engine.add_processor(proc)
    proc.setup()
    events = []
    bare_engine.on("*", events.append)
    feed(proc, [pair(), pair(), fists(), fists()])
    assert not [n for n in names(events) if n.startswith(("zoom", "left_hand", "right_hand"))]
    assert "control_paused" not in names(events)


def test_max_hands_two_alone_gives_per_hand_events_but_no_zoom(bare_engine):
    bare_engine.config.hand = HandConfig(max_hands=2)
    proc = GestureRulesProcessor()
    bare_engine.add_processor(proc)
    proc.setup()
    events = []
    bare_engine.on("*", events.append)
    feed(proc, [pair(left=(400, 300, 100)), pair(left=(400, 300, 20))])
    got = names(events)
    assert "left_hand_pinch_start" in got and "right_hand_pinch_start" in got
    assert "zoom_start" not in got


def test_single_pinch_click_is_delayed_while_two_hands_are_visible(bare_engine):
    bare_engine.config.hand = HandConfig(two_hand_enabled=True, two_hand_click_delay_s=0.2, two_fist_pause=False)
    proc = GestureRulesProcessor()
    bare_engine.add_processor(proc)
    proc.setup()
    events = []
    bare_engine.on("*", events.append)
    fired_on = None
    for i in range(6):
        feed(proc, [pair(right=(800, 300, 20), left=(400, 300, 100))], t0=i * 0.05)
        if fired_on is None and "pinch_start" in names(events):
            fired_on = i
    assert names(events).count("pinch_start") == 1
    assert fired_on is not None and fired_on >= 4  # 0.2 s at 50 ms per frame, not on the first pinched frame


# ------------------------------------------------------------------ mouse: zoom -> Ctrl + wheel
def test_zoom_event_becomes_ctrl_wheel(bare_engine, fake_pag):
    bare_engine.add_action(OSMouseAction(pyautogui_module=fake_pag, wheel_unit=1))
    bare_engine.setup()
    bare_engine.emit("zoom", scale=1.2, steps=3, x=1, y=1)
    calls = [(c[0], c[1]) for c in fake_pag.calls if c[0] in ("keyDown", "keyUp", "scroll")]
    assert calls[0] == ("keyDown", ("ctrl",)) and calls[-1] == ("keyUp", ("ctrl",))
    assert ("scroll", (3,)) in calls
    fake_pag.calls.clear()
    bare_engine.emit("zoom", scale=1.0, steps=0, x=1, y=1)
    assert fake_pag.calls == []
    bare_engine.emit("zoom", scale=0.8, steps=-2, x=1, y=1)
    assert ("scroll", (-2,)) in [(c[0], c[1]) for c in fake_pag.calls]


def test_ctrl_is_released_even_when_the_failsafe_fires(bare_engine, fake_pag):
    bare_engine.add_action(OSMouseAction(pyautogui_module=fake_pag, wheel_unit=1))
    bare_engine.setup()
    fake_pag.raise_on = "scroll"
    bare_engine.emit("zoom", steps=2)
    assert "keyUp" in fake_pag.names()


# ------------------------------------------------------------------ hand sensor
class ScriptedBackend:
    def __init__(self, hands):
        self.hands = hands
        self.closed = False

    def detect(self, rgb, ts_ms):
        return list(self.hands)

    def close(self):
        self.closed = True


def raw(label, score=0.9):
    lm = make_hand(handedness=label).landmarks
    return RawHand(label, score, lm)


def test_hand_sensor_puts_the_right_hand_first_in_two_hand_mode(bare_engine):
    cfg = HandConfig(two_hand_enabled=True)
    sensor = HandSensor(cfg, backend=ScriptedBackend([raw("Left"), raw("Right")]))
    bare_engine.add_sensor(sensor)
    ctx = make_ctx()
    sensor.process(ctx)
    assert [h.handedness for h in ctx.hands] == ["Right", "Left"]
    assert [h.index for h in ctx.hands] == [0, 1]


def test_hand_sensor_honours_an_explicit_primary(bare_engine):
    sensor = HandSensor(HandConfig(max_hands=2, primary="Left"), backend=ScriptedBackend([raw("Right"), raw("Left")]))
    bare_engine.add_sensor(sensor)
    ctx = make_ctx()
    sensor.process(ctx)
    assert ctx.hands[0].handedness == "Left"


def test_hand_sensor_rebuilds_its_tracker_when_two_hands_are_switched_on(bare_engine, monkeypatch):
    built = []

    def fake_create(cfg, mp):
        backend = ScriptedBackend([])
        built.append((cfg.hands_wanted, backend))
        return backend

    monkeypatch.setattr("open_ai_hci.sensors.hand_sensor.create_hand_backend", fake_create)
    bare_engine.config.hand = HandConfig()
    sensor = HandSensor()
    bare_engine.add_sensor(sensor)
    sensor.setup()
    sensor.reconfigure()
    assert len(built) == 1  # nothing changed
    bare_engine.config.hand.two_hand_enabled = True
    sensor.reconfigure()
    assert [n for n, _ in built] == [1, 2]
    assert built[0][1].closed and not built[1][1].closed


def test_hand_sensor_does_not_replace_an_injected_backend(bare_engine):
    backend = ScriptedBackend([])
    sensor = HandSensor(HandConfig(), backend=backend)
    bare_engine.add_sensor(sensor)
    sensor.setup()
    bare_engine.config.hand.two_hand_enabled = True
    sensor.reconfigure()
    assert sensor._backend is backend and not backend.closed


# ------------------------------------------------------------------ object sensor
class FakeObjects:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def detect(self, rgb, ts_ms):
        self.calls += 1
        return self.script.pop(0) if self.script else []

    def close(self):
        self.script = None


def objs(*items):
    return [RawObject(label, score, (10, 20, 30, 40)) for label, score in items]


def test_object_sensor_filters_sorts_and_emits_on_change(bare_engine):
    cfg = ObjectConfig(enabled=True, every_n_frames=1, max_results=2, score_threshold=0.5)
    backend = FakeObjects([
        objs(("cup", 0.6), ("person", 0.99), ("laptop", 0.9), ("book", 0.55), ("fork", 0.2)),
        objs(("cup", 0.7), ("laptop", 0.8)),   # same labels: no new event
        [],                                    # everything gone
    ])
    sensor = ObjectSensor(cfg, backend=backend)
    bare_engine.add_sensor(sensor)
    events = []
    bare_engine.on("objects_detected", events.append)
    ctxs = [make_ctx(t=i) for i in range(3)]
    for c in ctxs:
        sensor.process(c)
    assert [o.label for o in ctxs[0].objects] == ["laptop", "cup"]  # score order, person ignored, capped at 2
    assert ctxs[0].objects[0].bbox == (10, 20, 30, 40)
    assert len(events) == 2 and events[0].count == 2
    assert events[0].objects[0] == {"label": "laptop", "score": 0.9, "bbox": [10, 20, 30, 40]}
    assert events[1].objects == [] and ctxs[2].objects == []


def test_object_sensor_runs_every_nth_pass_and_reuses_the_result(bare_engine):
    backend = FakeObjects([objs(("cup", 0.9))])
    sensor = ObjectSensor(ObjectConfig(enabled=True, every_n_frames=3), backend=backend)
    bare_engine.add_sensor(sensor)
    seen = []
    for i in range(7):
        ctx = make_ctx(t=i)
        sensor.process(ctx)
        seen.append(len(ctx.objects))
    assert backend.calls == 3  # passes 0, 3, 6
    assert seen[:3] == [1, 1, 1]  # the first result is kept between passes


def test_object_sensor_allow_list_and_close(bare_engine):
    backend = FakeObjects([objs(("cup", 0.9), ("laptop", 0.9))])
    sensor = ObjectSensor(ObjectConfig(enabled=True, every_n_frames=1, allow_labels=["Laptop"]), backend=backend)
    bare_engine.add_sensor(sensor)
    ctx = make_ctx()
    sensor.process(ctx)
    assert [o.label for o in ctx.objects] == ["laptop"]
    sensor.close()
    assert backend.script is None and sensor._backend is None


def test_object_sensor_setup_builds_the_default_backend(bare_engine, monkeypatch):
    made = []
    monkeypatch.setattr("open_ai_hci.sensors.object_sensor.create_object_backend", lambda o, m: made.append(o) or FakeObjects([]))
    bare_engine.config.object.enabled = True
    sensor = ObjectSensor()
    bare_engine.add_sensor(sensor)
    sensor.setup()
    assert made == [bare_engine.config.object]


# ------------------------------------------------------------------ pose sensor
class FakePose:
    def __init__(self):
        self.calls = 0

    def detect(self, rgb, ts_ms):
        self.calls += 1
        from types import SimpleNamespace

        return [SimpleNamespace(landmarks=np.full((33, 3), 0.5), visibility=np.ones(33))]

    def close(self):
        pass


def test_pose_sensor_every_n_frames_reuses_the_last_pose(bare_engine):
    backend = FakePose()
    sensor = PoseSensor(PoseConfig(enabled=True, every_n_frames=2), backend=backend)
    bare_engine.add_sensor(sensor)
    lens = []
    for i in range(5):
        ctx = make_ctx(t=i)
        sensor.process(ctx)
        lens.append(len(ctx.poses))
    assert backend.calls == 3 and lens == [1] * 5


# ------------------------------------------------------------------ engine: live sensor switching
def test_engine_starts_and_stops_optional_sensors_live(monkeypatch):
    started = threading.Event()

    class QuickObject(ObjectSensor):
        def setup(self):
            self._backend = FakeObjects([])
            started.set()

    monkeypatch.setattr("open_ai_hci.engine.ObjectSensor", QuickObject)
    cfg = HCIConfig()
    cfg.mouse.enabled = False
    engine = HCIEngine(cfg)
    engine.sensors = [s for s in engine.sensors if isinstance(s, HandSensor)]
    engine._default_sensor_set = True
    engine._setup_done = True
    cfg.object.enabled = True
    engine.apply_config(cfg)
    assert started.wait(3)
    for _ in range(100):
        if any(isinstance(s, QuickObject) for s in engine.sensors):
            break
        threading.Event().wait(0.02)
    assert any(isinstance(s, QuickObject) for s in engine.sensors)
    cfg.object.enabled = False
    engine.apply_config(cfg)
    assert not any(isinstance(s, QuickObject) for s in engine.sensors)


def test_engine_records_a_failing_sensor_start(monkeypatch):
    class Broken(ObjectSensor):
        def setup(self):
            raise RuntimeError("model download failed")

    monkeypatch.setattr("open_ai_hci.engine.ObjectSensor", Broken)
    cfg = HCIConfig()
    engine = HCIEngine(cfg)
    engine.sensors = [s for s in engine.sensors if isinstance(s, HandSensor)]
    engine._default_sensor_set = True
    engine._setup_done = True
    errors = []
    engine.on("error", errors.append)
    cfg.object.enabled = True
    engine.apply_config(cfg)
    for _ in range(100):
        if "object" in engine.sensor_errors:
            break
        threading.Event().wait(0.02)
    assert "model download failed" in engine.sensor_errors["object"]
    assert not any(isinstance(s, Broken) for s in engine.sensors)


def test_wide_frames_scale_the_zoom_step(two):
    _, proc, _ = two
    feed(proc, [pair()], dt=0)
    assert proc._zoom.px_per_step == pytest.approx(60 * W / 1280)
