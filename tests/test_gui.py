"""The tkinter skin, driven for real when a display is available (skipped otherwise)."""
from __future__ import annotations

import os
import sys
import time

import pytest

tk = pytest.importorskip("tkinter")

from open_ai_hci.processors.ai.llm_router import ConnectionResult  # noqa: E402
from open_ai_hci.ui import gui as gui_module  # noqa: E402
from open_ai_hci.ui.gui import ControlPanel, main, tkinter_available  # noqa: E402
from open_ai_hci.ui.gui_model import FLAGS, ControlPanelModel, EngineRunner  # noqa: E402
from tests.test_gui_model import FakeEngine, FakeHTTP, wait_for  # noqa: E402


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError as exc:  # no display (plain CI shell): xvfb-run makes these run
        pytest.skip(f"no display: {exc}")
    r.withdraw()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def panel(root, tmp_path):
    model = ControlPanelModel(config_path=tmp_path / "config.yaml", runner=EngineRunner(FakeEngine), http=FakeHTTP(200, {"data": [{"id": "m"}]}), env={})
    p = ControlPanel(root, model, poll_ms=20)
    yield p
    model.stop()


def pump(root, seconds=0.15):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.005)


def test_tabs_are_named_as_specified(panel):
    names = [panel.notebook.tab(i, "text") for i in range(panel.notebook.index("end"))]
    assert names == [
        "Engine Controls", "Core Vision & Gestures", "Custom ONNX AI Model", "LLM Integration", "Live Camera View", "App Profiles",
    ]


def test_widgets_reflect_the_config(panel):
    assert panel.flag_vars["left_click"].get() and panel.flag_vars["right_pinch"].get() and panel.flag_vars["palm_pause"].get()
    assert not panel.flag_vars["llm_enabled"].get()
    assert panel.provider_var.get() == "Built-in Offline Micro-LLM (No external app)"
    assert panel.builtin_var.get() == "Qwen2.5-0.5B (Fast, ~400MB)"
    assert panel.builtin_frame.winfo_manager() and not panel.remote_frame.winfo_manager()
    panel.provider_var.set("Ollama (Local)")
    panel.on_provider()
    assert panel.url_var.get() == "http://localhost:11434/v1" and panel.model_var.get() == "llama3.2"
    assert panel.remote_frame.winfo_manager() and not panel.builtin_frame.winfo_manager()
    assert panel.slider_vars["smoothing"].get() == pytest.approx(0.2)
    assert panel.slider_labels["pinch"].cget("text") == "45"
    assert panel.key_entry.cget("show") != ""  # the API key is masked


def test_checkbox_and_slider_edit_the_model(panel):
    panel.flag_vars["palm_pause"].set(False)
    panel.tabs["vision"].update()
    panel._on_flag("palm_pause")
    assert panel.model.cfg.hand.pause_gesture == "none"
    panel._on_slider("pinch", 55.0)
    assert panel.model.cfg.hand.pinch_threshold_px == 55
    assert panel.slider_labels["pinch"].cget("text") == "55"
    panel._on_slider("smoothing", 0.33)
    assert panel.slider_labels["smoothing"].cget("text") == "0.33"
    assert set(panel.flag_vars) == set(FLAGS)


def test_provider_dropdown_autofills_url_and_model(panel):
    panel.provider_var.set("LM Studio (Local)")
    panel.on_provider()
    assert panel.url_var.get() == "http://localhost:1234/v1" and panel.model.cfg.llm.provider == "lmstudio"
    panel.provider_var.set("Google Gemini (Cloud)")
    panel.on_provider()
    assert panel.url_var.get().startswith("https://generativelanguage.googleapis.com") and panel.model_var.get() == "gemini-2.5-flash"
    panel.provider_var.set("Custom OpenAI-Compatible URL")
    panel.on_provider()
    assert panel.url_var.get() == ""


def test_typing_into_fields_updates_the_model(panel):
    panel.url_var.set("http://10.0.0.2:1234/v1")
    panel.model_var.set("qwen")
    panel.key_var.set("sk-typed")
    panel.onnx_path_var.set("models/a.onnx")
    panel.camera_var.set("1")
    assert panel.model.cfg.llm.base_url == "http://10.0.0.2:1234/v1" and panel.model.cfg.llm.model == "qwen"
    assert panel.model.api_key == "sk-typed" and panel.model.cfg.onnx.model_path == "models/a.onnx"
    assert panel.model.cfg.camera.source == 1


def test_engine_buttons_and_status_colours(root, panel):
    pump(root)
    assert panel.status_var.get() == "Stopped" and "disabled" in panel.stop_btn.state() and "disabled" not in panel.start_btn.state()
    panel.on_start()
    assert wait_for(lambda: panel.model.status == "Running")
    pump(root)
    assert panel.status_var.get() == "Running" and "disabled" in panel.start_btn.state()
    assert panel.fps_var.get() == "60 FPS"
    assert panel.status_dot.itemcget(panel._dot, "fill") == gui_module.STATUS_COLORS["Running"]
    panel.on_pause()
    pump(root)
    assert panel.status_var.get() == "Paused" and panel.status_dot.itemcget(panel._dot, "fill") == gui_module.STATUS_COLORS["Paused"]
    panel.on_pause()
    panel.on_stop()
    pump(root)
    assert panel.status_var.get() == "Stopped" and panel.fps_var.get() == ""


def test_restart_hint_and_error_message_are_shown(root, panel):
    panel.on_start()
    assert wait_for(lambda: panel.model.status == "Running")
    panel.flag_vars["llm_enabled"].set(True)
    panel._on_flag("llm_enabled")
    pump(root)
    assert "Stop, then Start" in panel.restart_var.get()
    panel.on_stop()
    panel.model.runner.error = "RuntimeError: camera 0 could not be opened"
    pump(root)
    assert "camera 0" in panel.error_var.get()


def test_test_connection_badge_goes_green_then_red(root, panel):
    panel.provider_var.set("LM Studio (Local)")
    panel.on_provider()
    panel.on_test_connection()
    assert panel.badge.cget("bg") == gui_module.BADGE_COLORS["busy"]
    assert wait_for(lambda: (pump(root, 0.05), panel.badge.cget("bg") == gui_module.BADGE_COLORS["ok"])[1])
    assert "connected" in panel.badge.cget("text") and "disabled" not in panel.test_btn.state()

    panel.provider_var.set("OpenAI (Cloud)")
    panel.on_provider()
    panel.on_test_connection()
    assert wait_for(lambda: (pump(root, 0.05), panel.badge.cget("bg") == gui_module.BADGE_COLORS["fail"])[1])
    assert "OPENAI_API_KEY" in panel.badge_msg.get()


def test_second_click_while_testing_is_ignored(panel):
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        return ConnectionResult(True, "ok", "ollama", "m")

    panel.model.test_connection = slow
    panel.on_test_connection()
    panel.on_test_connection()
    assert wait_for(lambda: panel._test_result is not None)
    assert calls == [1]


def test_save_profile_button_writes_config(panel, tmp_path):
    panel.on_save()
    assert (tmp_path / "config.yaml").is_file() and "Saved to" in panel.message_var.get()
    panel.save_key_var.set(True)
    panel.model.save_api_key = True
    panel.key_var.set("sk-plain")
    panel.on_save()
    assert "plain text" in panel.message_var.get()


def test_save_profile_error_is_shown(panel, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    panel.model.config_path = blocker / "config.yaml"  # a file where a folder is needed
    panel.on_save()
    assert panel.message_var.get().startswith("Could not save")


def test_send_command_box(panel):
    panel.command_var.set("scroll down")
    panel.on_send()
    assert "Start the engine" in panel.message_var.get() and panel.command_var.get() == "scroll down"


def test_record_dialog_refuses_while_engine_runs(root, panel):
    panel.on_start()
    assert wait_for(lambda: panel.model.runner.alive)
    panel.on_record()
    assert "Stop the engine" in panel.message_var.get()


# On a headless macOS CI runner a Tk Toplevel makes root.update() block forever (found by the faulthandler dump of the
# first macOS run). The dialog's logic is plain Python; these two tests still run on Linux, Windows and a real Mac desktop.
needs_toplevel = pytest.mark.skipif(
    sys.platform == "darwin" and bool(os.environ.get("CI")), reason="Tk Toplevel blocks in update() on headless macOS CI runners"
)


@needs_toplevel
def test_record_and_train_dialogs_run_subprocess_and_adopt_model(root, panel, monkeypatch):
    created = []
    real = gui_module._SubprocessDialog

    class Dialog(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            created.append(self)

    monkeypatch.setattr(gui_module, "_SubprocessDialog", Dialog)
    real_launch = ControlPanelModel.launch
    monkeypatch.setattr(ControlPanelModel, "launch", staticmethod(lambda argv: real_launch([sys.executable, "-c", "print('trained ok')"])))
    panel.on_train()
    dlg = created[-1]
    dlg.vars[1].set("models/new.onnx")
    dlg.run()
    assert wait_for(lambda: (pump(root, 0.05), "Finished (exit code 0)" in dlg.log.get("1.0", "end"))[1], timeout=10)
    text = dlg.log.get("1.0", "end")
    assert "trained ok" in text and "selected in the panel" in text
    assert panel.model.cfg.onnx.model_path == "models/new.onnx" and panel.flag_vars["onnx_enabled"].get()
    assert panel.onnx_path_var.get() == "models/new.onnx"
    dlg.close()


@needs_toplevel
def test_dialog_validation_errors_are_logged(root, panel, monkeypatch):
    created = []
    real = gui_module._SubprocessDialog
    monkeypatch.setattr(gui_module, "_SubprocessDialog", lambda *a, **k: created.append(real(*a, **k)) or created[-1])
    panel.on_record()
    dlg = created[-1]
    dlg.vars[0].set("bad label")
    dlg.run()
    assert "label must be" in dlg.log.get("1.0", "end")
    dlg.close()


def test_close_stops_the_engine_and_destroys_the_window(root, panel):
    panel.on_start()
    assert wait_for(lambda: panel.model.runner.alive)
    engine = panel.model.runner.engine
    panel.close()
    assert engine.stopped
    try:
        exists = bool(root.winfo_exists())
    except tk.TclError:  # some Tk builds raise once the root is destroyed
        exists = False
    assert not exists


# --------------------------------------------------------------------------- entry point
def test_main_reports_missing_tkinter(monkeypatch, capsys):
    monkeypatch.setattr(gui_module, "tkinter_available", lambda: False)
    assert main([]) == 1
    assert "tkinter is not available" in capsys.readouterr().err


def test_main_reports_missing_display(monkeypatch, capsys):
    def boom(*a, **k):
        raise tk.TclError("no display name")

    monkeypatch.setattr(tk, "Tk", boom)
    assert main([]) == 1
    assert "cannot open a window" in capsys.readouterr().err


def test_main_builds_the_panel_and_autostarts(monkeypatch, root, tmp_path):
    seen = {}
    monkeypatch.setattr(tk, "Tk", lambda: root)
    monkeypatch.setattr(root, "mainloop", lambda: seen.setdefault("looped", True))
    monkeypatch.setattr(gui_module.ControlPanel, "on_start", lambda self: seen.setdefault("started", True))
    assert main(["--config", str(tmp_path / "c.yaml"), "--autostart"]) == 0
    assert seen == {"looped": True, "started": True}


def test_tkinter_available_is_true_here():
    assert tkinter_available()


# ===================================================================== v0.3.0 additions
import numpy as np  # noqa: E402

from tests.conftest import make_ctx, make_hand  # noqa: E402


def test_websocket_controls_live_in_the_engine_tab(panel):
    assert panel.ws_port_var.get() == "8765"
    panel.ws_port_var.set("9100")
    assert panel.model.cfg.websocket.port == 9100
    panel.ws_port_var.set("abc")
    assert "number" in panel.message_var.get()
    panel.flag_vars["websocket"].set(True)
    panel._on_flag("websocket")
    assert panel.model.cfg.websocket.enabled


def test_builtin_model_dropdown_and_custom_gguf(panel):
    panel.builtin_var.set("Qwen2.5-1.5B (Smarter, ~980MB)")
    panel.on_builtin_model()
    assert panel.model.cfg.llm.model == "qwen2.5-1.5b"
    panel.builtin_var.set("Custom .gguf file...")
    panel.on_builtin_model()
    assert "Choose a .gguf" in panel.message_var.get()
    panel.gguf_var.set("/models/mine.gguf")
    assert panel.model.cfg.llm.model_path == "/models/mine.gguf" and panel.model.cfg.llm.model == "custom"


def test_download_button_runs_in_a_worker_and_reports(root, panel):
    started = []

    def slow():
        started.append(1)
        time.sleep(0.15)
        panel.model._llm_status = ("ready", "qwen2.5-0.5b loaded in 0.3s", 1.0)
        return ConnectionResult(True, "qwen2.5-0.5b loaded in 0.3s", "builtin", "qwen2.5-0.5b")

    panel.model.download_builtin = slow
    panel.on_load_model()
    panel.on_load_model()  # ignored while running
    assert "disabled" in panel.load_btn.state()
    assert wait_for(lambda: (pump(root, 0.05), "disabled" not in panel.load_btn.state())[1])
    assert started == [1] and "loaded" in panel.load_status_var.get()
    assert float(panel.load_bar.cget("value")) == 100


def test_download_progress_and_errors_reach_the_status_line(root, panel):
    panel.model._llm_status = ("downloading", "Downloading qwen2.5-0.5b: 40%", 0.4)
    pump(root, 0.1)
    assert panel.load_status_var.get().endswith("40%") and float(panel.load_bar.cget("value")) == pytest.approx(40)
    panel.model._llm_status = ("error", "builtin: the model could not be downloaded", None)
    pump(root, 0.1)
    assert "could not be downloaded" in panel.load_status_var.get() and float(panel.load_bar.cget("value")) == 0


def test_sensor_errors_are_listed_on_the_engine_tab(root, panel):
    panel.on_start()
    assert wait_for(lambda: panel.model.status == "Running")
    panel.model.runner.engine.sensor_errors["pose"] = "pose model download failed"
    pump(root, 0.1)
    assert "pose model download failed" in panel.sensor_var.get()


def select_tab(root, panel, key):
    panel.notebook.select(panel.tabs[key])
    root.update()
    panel._sync_live()


def test_live_view_shows_frames_only_on_its_tab(root, panel):
    panel.on_start()
    assert wait_for(lambda: panel.model.status == "Running")
    engine = panel.model.runner.engine
    pump(root, 0.1)
    assert not panel.model.live.attached
    select_tab(root, panel, "live")
    assert panel.model.live.attached
    engine.bus.emit("frame", ctx=make_ctx(hands=[make_hand(handedness="Right")], t=1.0))
    pump(root, 0.2)
    assert panel._live_item is not None and panel.live_canvas.itemcget(panel._live_text, "state") == "hidden"
    assert int(panel.live_canvas.cget("width")) == 640 and "hands: 1" in panel.live_info_var.get()
    select_tab(root, panel, "engine")
    pump(root, 0.2)
    assert not panel.model.live.attached and panel._live_item is None
    assert panel.live_canvas.itemcget(panel._live_text, "state") == "normal"


def test_live_view_works_without_pillow(root, panel, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pil(name, *a, **k):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no pillow")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    photo = panel._photo(np.zeros((20, 30, 3), np.uint8))
    assert photo.width() == 30 and photo.height() == 20


def test_live_view_checkboxes_drive_the_overlay_and_sensors(panel):
    for name, attr in (("show_pose", "pose"), ("show_objects", "objects")):
        panel.flag_vars[name].set(True)
        panel._on_flag(name)
        assert getattr(panel.model.live.options, attr)
    assert panel.model.cfg.pose.enabled and panel.model.cfg.object.enabled
    panel.flag_vars["show_hands"].set(False)
    panel._on_flag("show_hands")
    assert not panel.model.live.options.left_hand and not panel.model.live.options.right_hand
    panel.flag_vars["show_hands"].set(True)
    panel._on_flag("show_hands")
    assert panel.model.cfg.hand.max_hands == 2


def test_app_profiles_tab_edits_profiles_and_bindings(root, panel):
    panel.new_profile_var.set("chrome")
    panel.on_add_profile()
    assert panel.profile_list.get(0) == "chrome" and panel._selected_profile() == "chrome"
    panel.bind_event_var.set("zoom_in")
    panel.bind_key_var.set("ctrl+plus")
    panel.on_bind()
    assert panel.model.app_bindings("chrome") == {"zoom_in": "ctrl+plus"}
    assert panel.bind_tree.item("zoom_in", "values") == ("zoom_in", "ctrl+plus")
    panel.bind_key_var.set("press:")
    panel.on_bind()
    assert "Invalid hotkey" in panel.message_var.get()
    panel.match_var.set("chrome, msedge")
    panel.on_match_changed()
    assert panel.model.cfg.apps.profiles["chrome"]["match"] == ["chrome", "msedge"]
    panel.bind_tree.selection_set("zoom_in")
    panel.on_unbind()
    assert panel.model.app_bindings("chrome") == {}
    panel.new_profile_var.set("vlc")
    panel.on_add_profile()
    panel.on_remove_profile()
    assert panel.model.app_profile_names() == ["chrome"]
    panel.new_profile_var.set("bad name")
    panel.on_add_profile()
    assert "A profile name" in panel.message_var.get()


def test_bind_without_a_profile_asks_for_one(panel):
    panel.on_bind()
    assert "Add an app first" in panel.message_var.get()


def test_pick_window_fills_the_pattern(root, panel, monkeypatch):
    monkeypatch.setattr(ControlPanelModel, "active_window", staticmethod(lambda: ("vlc", "Movie - VLC")))
    panel.new_profile_var.set("player")
    panel.on_add_profile()
    panel._pick_window_now()
    assert panel.match_var.get() == "vlc" and panel.model.cfg.apps.profiles["player"]["match"] == "vlc"
    assert "Movie - VLC" in panel.app_now_var.get()
    monkeypatch.setattr(ControlPanelModel, "active_window", staticmethod(lambda: ("", "")))
    panel._pick_window_now()
    assert "Could not read" in panel.message_var.get()


def test_app_profiles_load_into_the_tab(root, tmp_path):
    from open_ai_hci import HCIConfig

    cfg = HCIConfig()
    cfg.apps.profiles = {"code": {"bindings": {"pinch_start": "ctrl+s"}}}
    model = ControlPanelModel(cfg, config_path=tmp_path / "c.yaml", runner=EngineRunner(FakeEngine), env={})
    p = ControlPanel(root, model, poll_ms=20)
    assert p._selected_profile() == "code" and p.bind_tree.item("pinch_start", "values") == ("pinch_start", "ctrl+s")
