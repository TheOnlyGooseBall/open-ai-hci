"""Per-app profile switching: window matching, bindings -> intents, temporary overrides."""
from __future__ import annotations

import sys

import pytest

from open_ai_hci import HCIConfig
from open_ai_hci.config import AppsConfig
from open_ai_hci.processors import app_context as ac
from open_ai_hci.processors.app_context import AppContextProcessor, apply_overrides, match_profile, parse_binding
from tests.conftest import make_ctx, names

PROFILES = {
    "chrome": {"bindings": {"gesture_peace": "alt+left", "zoom_in": "ctrl+plus"}},
    "powerpoint": {"match": ["powerpnt", "powerpoint"], "bindings": {"pinch_start": "press:right"}},
    "vlc": {"bindings": {"pinch_start": "space"}, "overrides": {"hand.pinch_threshold_px": 55}},
    "regex": {"match": "re:^term(inal)?$"},
}


def apps(**kw) -> AppsConfig:
    return AppsConfig(enabled=True, profiles=PROFILES, **kw)


# ------------------------------------------------------------------ pure helpers
@pytest.mark.parametrize(
    "app,title,expected",
    [
        ("chrome", "GitHub - Google Chrome", "chrome"),
        ("Code", "main.py - Visual Studio Code", ""),
        ("POWERPNT", "Deck.pptx", "powerpoint"),
        ("x", "Movie - VLC media player", "vlc"),
        ("Terminal", "", "regex"),
        ("", "", ""),
    ],
)
def test_match_profile(app, title, expected):
    assert match_profile(app, title, apps()) == expected


def test_default_profile_is_used_when_nothing_matches():
    assert match_profile("notepad", "x", apps(default_profile="vlc")) == "vlc"


def test_bad_regex_and_non_mapping_profiles_are_ignored():
    cfg = AppsConfig(enabled=True, profiles={"bad": {"match": "re:("}, "odd": "text", "ok": {}})  # type: ignore[dict-item]
    assert match_profile("ok", "", cfg) == "ok"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("ctrl+t", ("hotkey", {"keys": ["ctrl", "t"]})),
        (["Ctrl", "W"], ("hotkey", {"keys": ["ctrl", "w"]})),
        ("press:enter", ("press", {"key": "enter"})),
        ("type:hello", ("type", {"text": "hello"})),
        ("space", ("hotkey", {"keys": ["space"]})),
    ],
)
def test_parse_binding(value, expected):
    assert parse_binding(value) == expected


@pytest.mark.parametrize("bad", ["", "  ", [], "press:", "type:", "+"])
def test_parse_binding_rejects_empty(bad):
    with pytest.raises(ValueError):
        parse_binding(bad)


def test_apply_overrides_remembers_the_first_value_and_reports_unknown_paths():
    cfg, base = HCIConfig(), {}
    original = cfg.hand.pinch_threshold_px
    skipped = apply_overrides(cfg, {"hand.pinch_threshold_px": 99, "hand.nope": 1, "nothing.at_all": 2}, base)
    assert cfg.hand.pinch_threshold_px == 99
    assert skipped == ["hand.nope", "nothing.at_all"]
    apply_overrides(cfg, {"hand.pinch_threshold_px": 5}, base)
    assert base == {"hand.pinch_threshold_px": original}


def test_get_active_window_never_raises(monkeypatch):
    def boom():
        raise OSError("no display")

    monkeypatch.setattr(ac, "_linux_active_window", boom)
    monkeypatch.setattr(ac, "_windows_active_window", boom)
    monkeypatch.setattr(ac, "_macos_active_window", boom)
    assert ac.get_active_window() == ("", "")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX tool lookup")
def test_linux_without_x_tools_reports_nothing(monkeypatch):
    monkeypatch.setattr(ac.shutil, "which", lambda name: None)
    assert ac._linux_active_window() == ("", "")


# ------------------------------------------------------------------ processor
class Window:
    """A scriptable ``probe``."""

    def __init__(self, app="", title=""):
        self.value = (app, title)

    def __call__(self):
        return self.value


@pytest.fixture
def setup_proc(bare_engine, collect):
    def factory(window, **cfg_kw):
        bare_engine.config.apps = apps(**cfg_kw)
        proc = AppContextProcessor(probe=window, threaded=False)
        bare_engine.add_processor(proc)
        proc.setup()
        events, handler = collect()
        bare_engine.bus.on("*", handler)
        return proc, events

    return factory


def tick(proc, t):
    proc._poll_once()
    proc.process(make_ctx(t=t))


def test_app_changed_and_profile_events(setup_proc):
    win = Window("chrome", "Docs - Google Chrome")
    proc, events = setup_proc(win)
    tick(proc, 1.0)
    assert names(events) == ["app_changed", "app_profile_changed", "alert"]
    assert events[0].data["app_name"] == "chrome" and events[0].data["window_title"].startswith("Docs")
    assert events[1].data["profile"] == "chrome" and events[1].data["previous"] == ""
    events.clear()
    tick(proc, 2.0)  # nothing changed
    assert events == []
    win.value = ("chrome", "Another tab - Google Chrome")  # only the title changed: same app, same profile
    tick(proc, 3.0)
    assert events == []
    win.value = ("notepad", "x")
    tick(proc, 4.0)
    assert names(events) == ["app_changed", "app_profile_changed"]
    assert events[1].data["profile"] == "" and proc.profile == ""


def test_bindings_become_intents_only_for_the_active_profile(setup_proc, bare_engine):
    win = Window("chrome", "")
    proc, events = setup_proc(win)
    tick(proc, 1.0)
    events.clear()
    bare_engine.bus.emit("gesture_peace")
    intents = [e for e in events if e.name == "intent"]
    assert len(intents) == 1
    data = intents[0].data
    assert data["intent"] == "hotkey" and data["args"] == {"keys": ["alt", "left"]} and data["origin"] == "app_profile"
    assert data["context"]["profile"] == "chrome"
    # the same event under another profile maps to another key; an unbound profile maps to nothing
    win.value = ("vlc", "")
    tick(proc, 2.0)
    events.clear()
    bare_engine.bus.emit("gesture_peace")
    assert not [e for e in events if e.name == "intent"]
    bare_engine.bus.emit("pinch_start", x=1, y=1)
    assert [e.data["args"] for e in events if e.name == "intent"] == [{"keys": ["space"]}]


def test_binding_cooldown_and_bad_binding(setup_proc, bare_engine):
    win = Window("chrome", "")
    proc, events = setup_proc(win)
    tick(proc, 1.0)
    events.clear()
    bare_engine.bus.emit("gesture_peace")
    bare_engine.bus.emit("gesture_peace")  # inside the cooldown
    assert len([e for e in events if e.name == "intent"]) == 1
    bare_engine.config.apps.profiles["chrome"]["bindings"]["zoom_in"] = ""
    events.clear()
    bare_engine.bus.emit("zoom_in", steps=1, scale=1.1)
    assert not [e for e in events if e.name == "intent"]


def test_press_binding(setup_proc, bare_engine):
    proc, events = setup_proc(Window("POWERPNT", ""))
    tick(proc, 1.0)
    events.clear()
    bare_engine.bus.emit("pinch_start", x=0, y=0)
    assert [(e.data["intent"], e.data["args"]) for e in events if e.name == "intent"] == [("press", {"key": "right"})]


def test_overrides_apply_and_revert(setup_proc, bare_engine):
    original = bare_engine.config.hand.pinch_threshold_px
    win = Window("vlc", "")
    proc, _ = setup_proc(win)
    tick(proc, 1.0)
    assert bare_engine.config.hand.pinch_threshold_px == 55
    win.value = ("chrome", "")
    tick(proc, 2.0)
    assert bare_engine.config.hand.pinch_threshold_px == original
    win.value = ("vlc", "")
    tick(proc, 3.0)
    proc.close()  # shutting down must hand the user's settings back
    assert bare_engine.config.hand.pinch_threshold_px == original


def test_invalid_overrides_are_reverted(setup_proc, bare_engine):
    original = bare_engine.config.hand.pinch_threshold_px
    bare_engine.config.apps.profiles = {"bad": {"overrides": {"hand.pinch_threshold_px": -5}}}
    proc = AppContextProcessor(probe=Window("bad", ""), threaded=False)
    bare_engine.add_processor(proc)
    proc.setup()
    tick(proc, 1.0)
    assert bare_engine.config.hand.pinch_threshold_px == original
    assert proc.profile == "bad"


def test_reconfigure_resubscribes_and_does_not_recurse(setup_proc, bare_engine):
    win = Window("vlc", "")
    proc, events = setup_proc(win)
    tick(proc, 1.0)
    bare_engine.apply_config(bare_engine.config)  # reconfigure() hook while overrides are live: no recursion
    assert bare_engine.config.hand.pinch_threshold_px == 55
    bare_engine.config.apps.profiles["vlc"]["bindings"]["left_hand_pinch_start"] = "k"
    bare_engine.apply_config(bare_engine.config)
    events.clear()
    bare_engine.bus.emit("left_hand_pinch_start", x=0, y=0)
    assert [e.data["args"] for e in events if e.name == "intent"] == [{"keys": ["k"]}]


def test_close_unsubscribes(setup_proc, bare_engine):
    proc, events = setup_proc(Window("chrome", ""))
    tick(proc, 1.0)
    proc.close()
    events.clear()
    bare_engine.bus.emit("gesture_peace")
    assert not [e for e in events if e.name == "intent"]


def test_threaded_polling_picks_up_window_changes(bare_engine):
    import threading

    bare_engine.config.apps = apps(poll_s=0.05)
    seen = threading.Event()

    def probe():
        seen.set()
        return "vlc", "clip"

    proc = AppContextProcessor(probe=probe)
    bare_engine.add_processor(proc)
    proc.setup()
    try:
        assert seen.wait(2)
        for _ in range(100):
            if proc._latest == ("vlc", "clip"):
                break
            threading.Event().wait(0.02)
        proc.process(make_ctx(t=1.0))
        assert proc.app_name == "vlc" and proc.profile == "vlc"
    finally:
        proc.close()
    assert proc._thread is None


def test_engine_builds_the_processor_when_enabled():
    from open_ai_hci import HCIEngine

    cfg = HCIConfig()
    cfg.apps = apps()
    engine = HCIEngine(cfg, sensors=[])
    assert any(isinstance(p, AppContextProcessor) for p in engine.processors)
    assert any(a.name == "os_keyboard" for a in engine.actions)


def test_app_profiles_round_trip_through_yaml(tmp_path):
    cfg = HCIConfig()
    cfg.apps = apps(default_profile="chrome")
    path = tmp_path / "config.yaml"
    cfg.save(path)
    back = HCIConfig.load(path)
    assert back.apps.profiles == PROFILES and back.apps.default_profile == "chrome"


