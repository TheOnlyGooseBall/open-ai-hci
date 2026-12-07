"""Desktop control panel built with the standard library's ``tkinter`` (no extra dependencies).

Launch it with::

    open-ai-hci gui                      # or:  python examples/06_desktop_gui.py
    open-ai-hci gui --config my.yaml     # edit / save a different profile
    open-ai-hci gui --autostart          # start the engine straight away

Tabs:

* **Engine Controls**: Start / Stop, Pause / Resume and a live ``Running`` / ``Paused`` / ``Stopped`` status.
* **Core Vision & Gestures**: hand cursor, pinch left-click, middle-pinch right-click, open-palm pause toggle,
  diagnostic HUD, cursor smoothing and pinch-threshold sliders (applied live).
* **Custom ONNX AI Model**: enable a trained model, pick the ``.onnx`` file, confidence slider, and one-click
  *Record Gesture* / *Train Model* launchers.
* **LLM Integration**: provider dropdown (default: the **Built-in Offline Micro-LLM**, then Ollama, LM Studio, custom
  OpenAI-compatible, OpenAI, Anthropic, Gemini). The built-in model has a size dropdown and a **Download / Load Model**
  button; every provider has a **Test Connection** badge and a box to try a command.
* **Live Camera View**: the mirrored camera feed with switchable overlays (left / right hand skeletons, 33-joint body
  skeleton, background object boxes, cursor target & pinch status).
* **App Profiles**: bind gestures to hotkeys per application (``chrome``, ``code``, ``vlc`` ...); the profile follows the
  active window automatically.

Tab 1 also has the **WebSocket Bridge** switch and port for the Unity / web integrations.

**Save Profile** writes everything to ``config.yaml`` (``open-ai-hci --config config.yaml`` runs with it). The API key is
only written if you tick *remember key*; otherwise use the ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY``
environment variables.

All behaviour lives in :mod:`open_ai_hci.ui.gui_model` (tested without a display); this file is the thin tkinter skin.
"""
from __future__ import annotations

import argparse
import base64
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .gui_model import (
    BUILTIN_CHOICES,
    FLAGS,
    GESTURE_EVENTS,
    PROVIDERS,
    SLIDERS,
    ControlPanelModel,
)

__all__ = ["ControlPanel", "main", "tkinter_available"]

STATUS_COLORS = {"Running": "#2e9e44", "Paused": "#d9a300", "Stopped": "#8a8a8a", "Starting": "#3b82f6"}
BADGE_COLORS = {"ok": "#2e9e44", "fail": "#c62828", "idle": "#8a8a8a", "busy": "#3b82f6"}


def tkinter_available() -> bool:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    return True


class ControlPanel:
    """The tabbed window. Create it with a ``tk.Tk()`` root and a :class:`ControlPanelModel`.

    Args:
        root: The ``tkinter.Tk`` window.
        model: Settings + engine controller (default: loads ``config.yaml`` if present).
        poll_ms: How often the status line refreshes.
        live_poll_ms: How often the Live Camera View checks for a new frame.
    """

    def __init__(self, root: Any, model: ControlPanelModel | None = None, *, poll_ms: int = 250, live_poll_ms: int = 40) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        self.model = model or ControlPanelModel()
        self.poll_ms = poll_ms
        self.live_poll_ms = live_poll_ms
        self._busy_setting = False  # True while we write model values back into widgets
        self._test_result: Any = None
        self._test_running = False
        self._after_id: str | None = None
        self._live_after_id: str | None = None
        self._load_result: Any = None
        self._load_running = False
        self._live_serial = -1
        self._live_image: Any = None  # keeps a reference: tkinter drops images that Python no longer holds
        self.flag_vars: dict[str, Any] = {}
        self.slider_vars: dict[str, Any] = {}
        self.slider_labels: dict[str, Any] = {}

        root.title("open-ai-hci Control Panel")
        root.minsize(640, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if sys.platform.startswith("linux"):  # the default Linux theme is hard to read; Windows / macOS keep the native one
            try:
                ttk.Style().theme_use("clam")
            except tk.TclError:  # pragma: no cover - theme missing
                pass

        outer = ttk.Frame(root, padding=10)
        outer.pack(fill="both", expand=True)
        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)
        self.tabs = {}
        for key, title, builder in (
            ("engine", "Engine Controls", self._build_engine_tab),
            ("vision", "Core Vision & Gestures", self._build_vision_tab),
            ("onnx", "Custom ONNX AI Model", self._build_onnx_tab),
            ("llm", "LLM Integration", self._build_llm_tab),
            ("live", "Live Camera View", self._build_live_tab),
            ("apps", "App Profiles", self._build_apps_tab),
        ):
            frame = ttk.Frame(self.notebook, padding=14)
            self.notebook.add(frame, text=title)
            self.tabs[key] = frame
            builder(frame)
        self._build_footer(outer)
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self._sync_live())
        self.refresh_from_model()
        self._tick()
        self._live_tick()

    # ================================================================== tab: engine
    def _build_engine_tab(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        box = ttk.Frame(parent)
        box.pack(fill="x")
        self.status_dot = tk.Canvas(box, width=26, height=26, highlightthickness=0)
        self.status_dot.grid(row=0, column=0, padx=(0, 10))
        self._dot = self.status_dot.create_oval(3, 3, 23, 23, fill=STATUS_COLORS["Stopped"], outline="")
        self.status_var = tk.StringVar(value="Stopped")
        ttk.Label(box, textvariable=self.status_var, font=("TkDefaultFont", 20, "bold")).grid(row=0, column=1, sticky="w")
        self.fps_var = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.fps_var).grid(row=0, column=2, sticky="e", padx=(20, 0))
        box.columnconfigure(2, weight=1)

        buttons = ttk.Frame(parent)
        buttons.pack(fill="x", pady=(18, 6))
        self.start_btn = ttk.Button(buttons, text="Start", command=self.on_start)
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self.on_stop)
        self.pause_btn = ttk.Button(buttons, text="Pause / Resume", command=self.on_pause)
        for b in (self.start_btn, self.stop_btn, self.pause_btn):
            b.pack(side="left", padx=(0, 8))

        cam = ttk.Frame(parent)
        cam.pack(fill="x", pady=(14, 0))
        ttk.Label(cam, text="Camera (index, video file or URL):").pack(side="left")
        self.camera_var = tk.StringVar()
        entry = ttk.Entry(cam, textvariable=self.camera_var, width=22)
        entry.pack(side="left", padx=8)
        self.camera_var.trace_add("write", lambda *_: None if self._busy_setting else self.model.set_camera(self.camera_var.get()))

        ws = ttk.LabelFrame(parent, text="Game engines & web pages", padding=8)
        ws.pack(fill="x", pady=(16, 0))
        self._add_flag(ws, "websocket")
        port_row = ttk.Frame(ws)
        port_row.pack(fill="x", pady=(2, 0))
        ttk.Label(port_row, text="Port:").pack(side="left")
        self.ws_port_var = tk.StringVar()
        ttk.Spinbox(port_row, from_=1024, to=65535, width=8, textvariable=self.ws_port_var).pack(side="left", padx=6)
        self.ws_port_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("ws_port", self.ws_port_var.get())))
        token_row = ttk.Frame(ws)
        token_row.pack(fill="x", pady=(4, 0))
        ttk.Label(token_row, text="Access token (optional):").pack(side="left")
        self.ws_token_var = tk.StringVar()
        ttk.Entry(token_row, textvariable=self.ws_token_var, width=26, show="*").pack(side="left", padx=6)
        self.ws_token_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("ws_token", self.ws_token_var.get())))
        ttk.Label(
            ws, text="Listens on 127.0.0.1 only (this computer). With a token, clients connect to ws://127.0.0.1:PORT/?token=... Needs: pip install \"open-ai-hci[ai]\". Applies after Stop, then Start.\n"
            "Open integrations/web/demo.html in a browser to see the live hand skeleton.",
            foreground="#666666", justify="left", wraplength=520,
        ).pack(anchor="w", pady=(6, 0))

        self.error_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.error_var, foreground="#c62828", wraplength=500, justify="left").pack(anchor="w", pady=(14, 0))
        self.sensor_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.sensor_var, foreground="#b26a00", wraplength=500, justify="left").pack(anchor="w", pady=(6, 0))
        self.restart_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.restart_var, foreground="#b26a00", wraplength=500, justify="left").pack(anchor="w", pady=(6, 0))
        ttk.Label(
            parent,
            text="Left click: pinch thumb + index.  Right click: thumb + middle finger.\nHold an open palm for a second to pause or resume "
            "(two fists pause at once).",
            foreground="#666666",
        ).pack(anchor="w", pady=(18, 0))

    # ============================================================ tab: core vision
    def _build_vision_tab(self, parent: Any) -> None:
        ttk = self.ttk
        for name in ("hand_cursor", "left_click", "right_pinch", "palm_pause", "two_hand", "hud", "dwell", "audit"):
            self._add_flag(parent, name)
        if not self.model.hud_supported:
            self.hud_check.state(["disabled"])
            ttk.Label(parent, text="The HUD window cannot run next to this panel on macOS.", foreground="#666666").pack(anchor="w")
        ttk.Separator(parent).pack(fill="x", pady=12)
        self._add_slider(parent, "smoothing")
        self._add_slider(parent, "pinch")
        self._add_slider(parent, "dwell_time")
        ttk.Label(parent, text="Slider changes apply instantly to a running engine. The audit log (open-ai-hci-audit.jsonl) applies after Stop, then Start.", foreground="#666666").pack(anchor="w", pady=(8, 0))

    def _add_flag(self, parent: Any, name: str, *, pack: bool = True) -> Any:
        tk, ttk = self.tk, self.ttk
        var = tk.BooleanVar()
        self.flag_vars[name] = var
        check = ttk.Checkbutton(parent, text=FLAGS[name], variable=var, command=lambda n=name: self._on_flag(n))
        if pack:
            check.pack(anchor="w", pady=3)
        if name == "hud":
            self.hud_check = check
        return check

    def _add_slider(self, parent: Any, name: str) -> None:
        tk, ttk = self.tk, self.ttk
        label, lo, hi, _ = SLIDERS[name]
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text=label).pack(side="left")
        value_label = ttk.Label(row, width=7, anchor="e")
        value_label.pack(side="right")
        self.slider_labels[name] = value_label
        var = tk.DoubleVar(value=lo)
        self.slider_vars[name] = var
        scale = ttk.Scale(parent, from_=lo, to=hi, variable=var, command=lambda v, n=name: self._on_slider(n, float(v)))
        scale.pack(fill="x", pady=(2, 4))

    def _on_flag(self, name: str) -> None:
        if self._busy_setting:
            return
        problem = self.model.set_flag(name, self.flag_vars[name].get())
        self._say(problem)

    def _on_slider(self, name: str, value: float) -> None:
        shown = f"{value:.2f}" if SLIDERS[name][3] < 1 else f"{value:.0f}"
        self.slider_labels[name].configure(text=shown)
        if self._busy_setting:
            return
        self._say(self.model.set_value(name, value))

    # =========================================================== tab: ONNX model
    def _build_onnx_tab(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        self._add_flag(parent, "onnx_enabled")
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(10, 0))
        ttk.Label(row, text="Model file (.onnx):").pack(side="left")
        self.onnx_path_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.onnx_path_var).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(row, text="Browse...", command=self.on_browse_onnx).pack(side="left")
        self.onnx_path_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("onnx_path", self.onnx_path_var.get())))
        self._add_slider(parent, "onnx_confidence")
        ttk.Separator(parent).pack(fill="x", pady=14)
        ttk.Label(parent, text="Train your own gestures (e.g. a peace sign = right click):").pack(anchor="w")
        buttons = ttk.Frame(parent)
        buttons.pack(fill="x", pady=8)
        ttk.Button(buttons, text="Record Gesture...", command=self.on_record).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="Train Model...", command=self.on_train).pack(side="left")
        ttk.Label(
            parent,
            text="1. Record 100-300 samples per gesture, plus a 'none' class of relaxed poses.\n2. Train: a model + labels file are written.\n"
            "3. It is selected here automatically. A label called right_click triggers a right click.",
            foreground="#666666", justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def on_browse_onnx(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(title="Choose a gesture model", filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")])
        if path:
            self.onnx_path_var.set(path)

    def on_record(self) -> None:
        reason = self.model.camera_busy_reason()
        if reason:
            self._say(reason)
            return
        _SubprocessDialog(self, "Record Gesture", fields=[("Label", "right_click"), ("Samples", "150"), ("Save to", "data/gestures.csv")],
                          build=lambda v: self.model.record_command(v[0], int(v[1] or 0), v[2]), run_label="Start recording")

    def on_train(self) -> None:
        _SubprocessDialog(self, "Train Model", fields=[("Recording", "data/gestures.csv"), ("Model output", "models/gestures.onnx")],
                          build=lambda v: self.model.train_command(v[0], v[1]), run_label="Train",
                          on_success=self._adopt_model)

    def _adopt_model(self, values: list[str]) -> None:
        self.model.adopt_trained_model(values[1])
        self.refresh_from_model()

    # ============================================================== tab: LLM
    def _build_llm_tab(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        self._add_flag(parent, "llm_enabled")
        top = ttk.Frame(parent)
        top.pack(fill="x", pady=(10, 0))
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Provider").grid(row=0, column=0, sticky="w", pady=4)
        self.provider_var = tk.StringVar()
        self.provider_box = ttk.Combobox(top, textvariable=self.provider_var, values=[p.label for p in PROVIDERS], state="readonly")
        self.provider_box.grid(row=0, column=1, sticky="ew", padx=8)
        self.provider_box.bind("<<ComboboxSelected>>", lambda _e: self.on_provider())

        self.llm_body = ttk.Frame(parent)
        self.llm_body.pack(fill="x")

        # ---- built-in offline model
        self.builtin_frame = ttk.Frame(self.llm_body)
        bg = self.builtin_frame
        bg.columnconfigure(1, weight=1)
        ttk.Label(bg, text="Model size").grid(row=0, column=0, sticky="w", pady=4)
        self.builtin_var = tk.StringVar()
        self.builtin_box = ttk.Combobox(bg, textvariable=self.builtin_var, values=[label for label, _ in BUILTIN_CHOICES], state="readonly")
        self.builtin_box.grid(row=0, column=1, sticky="ew", padx=8)
        self.builtin_box.bind("<<ComboboxSelected>>", lambda _e: self.on_builtin_model())
        ttk.Label(bg, text=".gguf file").grid(row=1, column=0, sticky="w", pady=4)
        file_row = ttk.Frame(bg)
        file_row.grid(row=1, column=1, sticky="ew", padx=8)
        self.gguf_var = tk.StringVar()
        ttk.Entry(file_row, textvariable=self.gguf_var).pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Browse...", command=self.on_browse_gguf).pack(side="left", padx=(6, 0))
        self.gguf_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("model_path", self.gguf_var.get())))
        load_row = ttk.Frame(bg)
        load_row.grid(row=2, column=1, sticky="w", padx=8, pady=(8, 0))
        self.load_btn = ttk.Button(load_row, text="Download / Load Model", command=self.on_load_model)
        self.load_btn.pack(side="left")
        self.load_bar = ttk.Progressbar(load_row, length=160, mode="determinate", maximum=100)
        self.load_bar.pack(side="left", padx=10)
        self.load_status_var = tk.StringVar()
        ttk.Label(bg, textvariable=self.load_status_var, wraplength=480, justify="left", foreground="#444444").grid(
            row=3, column=1, sticky="w", padx=8, pady=(4, 0))
        ttk.Label(
            bg, text="Runs fully offline on this computer (llama.cpp). The first use downloads the model once to ~/.cache/open_ai_hci/llm.\n"
            "Needs: pip install -e \".[local-llm]\"", foreground="#666666", wraplength=480, justify="left",
        ).grid(row=4, column=1, sticky="w", padx=8, pady=(6, 0))

        # ---- server / cloud providers
        self.remote_frame = ttk.Frame(self.llm_body)
        grid = self.remote_frame
        grid.columnconfigure(1, weight=1)
        ttk.Label(grid, text="Base URL").grid(row=0, column=0, sticky="w", pady=4)
        self.url_var = tk.StringVar()
        ttk.Entry(grid, textvariable=self.url_var).grid(row=0, column=1, sticky="ew", padx=8)
        self.url_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("base_url", self.url_var.get())))

        ttk.Label(grid, text="Model name").grid(row=1, column=0, sticky="w", pady=4)
        self.model_var = tk.StringVar()
        ttk.Entry(grid, textvariable=self.model_var).grid(row=1, column=1, sticky="ew", padx=8)
        self.model_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("model", self.model_var.get())))

        ttk.Label(grid, text="API key").grid(row=2, column=0, sticky="w", pady=4)
        self.key_var = tk.StringVar()
        self.key_entry = ttk.Entry(grid, textvariable=self.key_var, show="•")
        self.key_entry.grid(row=2, column=1, sticky="ew", padx=8)
        self.key_var.trace_add("write", lambda *_: None if self._busy_setting else self._say(self.model.set_text("api_key", self.key_var.get())))
        ttk.Label(
            grid, text="Optional for local servers. Or set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY.",
            foreground="#666666", wraplength=400, justify="left",
        ).grid(row=3, column=1, sticky="w", padx=8)
        self.save_key_var = tk.BooleanVar()
        ttk.Checkbutton(grid, text="Remember the key in config.yaml (stored as plain text)", variable=self.save_key_var,
                        command=lambda: setattr(self.model, "save_api_key", self.save_key_var.get())).grid(row=4, column=1, sticky="w", padx=8, pady=(4, 0))

        test = ttk.Frame(parent)
        test.pack(fill="x", pady=(14, 0))
        self.test_btn = ttk.Button(test, text="Test Connection", command=self.on_test_connection)
        self.test_btn.pack(side="left")
        self.badge = tk.Label(test, text=" not tested ", bg=BADGE_COLORS["idle"], fg="white", padx=8, pady=2)
        self.badge.pack(side="left", padx=10)
        self.badge_msg = tk.StringVar()
        ttk.Label(parent, textvariable=self.badge_msg, wraplength=500, justify="left", foreground="#444444").pack(anchor="w", pady=(6, 0))

        ttk.Separator(parent).pack(fill="x", pady=12)
        ttk.Label(parent, text="Try a command (engine must be running):").pack(anchor="w")
        cmd = ttk.Frame(parent)
        cmd.pack(fill="x", pady=4)
        self.command_var = tk.StringVar()
        entry = ttk.Entry(cmd, textvariable=self.command_var)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda _e: self.on_send())
        ttk.Button(cmd, text="Send", command=self.on_send).pack(side="left", padx=(8, 0))

    def _show_llm_section(self) -> None:
        """Built-in model controls for the offline provider, URL / key fields for every other one."""
        builtin = self.model.cfg.llm.provider == "builtin"
        (self.remote_frame if builtin else self.builtin_frame).pack_forget()
        (self.builtin_frame if builtin else self.remote_frame).pack(fill="x")

    def on_builtin_model(self) -> None:
        self._say(self.model.set_builtin_model(self.builtin_var.get()))
        self._set_badge("idle", "not tested", "")

    def on_browse_gguf(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(title="Choose a GGUF model", filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")])
        if path:
            self.gguf_var.set(path)
            self.builtin_var.set(dict((k, label) for label, k in BUILTIN_CHOICES)["custom"])
            self.on_builtin_model()

    def on_load_model(self) -> None:
        if self._load_running:
            return
        self._load_running = True
        self.load_btn.state(["disabled"])
        self.load_status_var.set("Starting...")

        def work() -> None:
            self._load_result = self.model.download_builtin()

        threading.Thread(target=work, name="open-ai-hci-gui-llm-load", daemon=True).start()

    def on_provider(self) -> None:
        url, model = self.model.set_provider(self.provider_var.get())
        self._busy_setting = True
        try:
            self.url_var.set(url)
            self.model_var.set(model)
            self.builtin_var.set(self.model.builtin_label())
        finally:
            self._busy_setting = False
        self._show_llm_section()
        self._set_badge("idle", "not tested", "")

    def on_test_connection(self) -> None:
        if self._test_running:
            return
        self._test_running = True
        self._set_badge("busy", "testing...", "")
        self.test_btn.state(["disabled"])

        def work() -> None:
            self._test_result = self.model.test_connection()

        threading.Thread(target=work, name="open-ai-hci-gui-test", daemon=True).start()

    def on_send(self) -> None:
        problem = self.model.send_command(self.command_var.get())
        self._say(problem or "Sent. Watch the HUD / console for the result.")
        if not problem:
            self.command_var.set("")

    def _set_badge(self, kind: str, text: str, message: str) -> None:
        self.badge.configure(text=f" {text} ", bg=BADGE_COLORS[kind])
        self.badge_msg.set(message)

    # ======================================================== tab: live camera
    def _build_live_tab(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        bar = ttk.Frame(parent)
        bar.pack(fill="x")
        for name in ("show_hands", "show_pose", "show_objects", "show_cursor"):
            self._add_flag(bar, name, pack=False).pack(side="left", padx=(0, 12))
        self.live_canvas = tk.Canvas(parent, width=640, height=360, bg="#101010", highlightthickness=0)
        self.live_canvas.pack(pady=(10, 4))
        self._live_text = self.live_canvas.create_text(
            320, 180, fill="#9a9a9a", text="Start the engine to see the camera.", font=("TkDefaultFont", 12), width=560, justify="center"
        )
        self._live_item: int | None = None
        self.live_info_var = tk.StringVar()
        ttk.Label(parent, textvariable=self.live_info_var, foreground="#444444").pack(anchor="w")
        ttk.Label(
            parent,
            text="Blue = left hand, green = right hand, pink = body (33 joints), yellow = objects. The picture is mirrored like a mirror.\n"
            "Show Left/Right Hands tracks both hands; Pose and Objects download a small model on first use "
            "(a failure is shown on the Engine tab).",
            foreground="#666666", wraplength=600, justify="left",
        ).pack(anchor="w", pady=(6, 0))

    def _sync_live(self) -> None:
        """Only render frames while the camera tab is visible and the engine is running."""
        try:
            visible = self.notebook.select() == str(self.tabs["live"])
        except Exception:  # pragma: no cover - window closing
            visible = False
        self.model.sync_live_feed(visible)

    def _photo(self, bgr: Any) -> Any:
        """A ``tkinter`` image of a BGR array: Pillow when installed, else PNG data (Tk 8.6 reads PNG natively)."""
        try:
            from PIL import Image, ImageTk
        except ImportError:
            from .overlay import encode_png

            return self.tk.PhotoImage(data=base64.b64encode(encode_png(bgr)).decode("ascii"))
        return ImageTk.PhotoImage(Image.fromarray(bgr[:, :, ::-1]))

    def _live_tick(self) -> None:
        self._sync_live()
        serial, img = self.model.live.latest()
        if img is None:
            if self._live_item is not None:
                self.live_canvas.delete(self._live_item)
                self._live_item, self._live_serial, self._live_image = None, -1, None
            self.live_canvas.itemconfigure(self._live_text, state="normal")
            self.live_info_var.set("")
        elif serial != self._live_serial:
            self._live_serial = serial
            self._live_image = self._photo(img)
            h, w = img.shape[:2]
            self.live_canvas.configure(width=w, height=h)
            self.live_canvas.coords(self._live_text, w // 2, h // 2)
            self.live_canvas.itemconfigure(self._live_text, state="hidden")
            if self._live_item is None:
                self._live_item = self.live_canvas.create_image(0, 0, anchor="nw", image=self._live_image)
            else:
                self.live_canvas.itemconfigure(self._live_item, image=self._live_image)
            self.live_info_var.set(self.model.live.info)
        self._live_after_id = self.root.after(self.live_poll_ms, self._live_tick)

    # ======================================================= tab: app profiles
    def _build_apps_tab(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        self._add_flag(parent, "apps_enabled")
        ttk.Label(
            parent, text="Gestures can do different things in different programs: the profile follows the window you are using.",
            foreground="#666666", wraplength=600, justify="left",
        ).pack(anchor="w", pady=(0, 8))
        body = ttk.Frame(parent)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=(0, 12))
        ttk.Label(left, text="Apps").pack(anchor="w")
        self.profile_list = tk.Listbox(left, height=10, exportselection=False, width=18)
        self.profile_list.pack(fill="y", expand=True)
        self.profile_list.bind("<<ListboxSelect>>", lambda _e: self._show_profile())
        add = ttk.Frame(left)
        add.pack(fill="x", pady=(6, 0))
        self.new_profile_var = tk.StringVar()
        ttk.Entry(add, textvariable=self.new_profile_var, width=12).pack(side="left")
        ttk.Button(add, text="Add", width=5, command=self.on_add_profile).pack(side="left", padx=(4, 0))
        ttk.Button(left, text="Remove selected", command=self.on_remove_profile).pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        match = ttk.Frame(right)
        match.pack(fill="x")
        ttk.Label(match, text="Matches app / window containing:").pack(side="left")
        self.match_var = tk.StringVar()
        entry = ttk.Entry(match, textvariable=self.match_var)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<FocusOut>", lambda _e: self.on_match_changed())
        entry.bind("<Return>", lambda _e: self.on_match_changed())
        ttk.Button(match, text="Pick window (3 s)", command=self.on_pick_window).pack(side="left")
        ttk.Label(right, text="Comma-separated, case-insensitive (chrome, code, powerpnt, vlc). Start with re: for a regular expression.",
                  foreground="#666666", wraplength=420, justify="left").pack(anchor="w", pady=(2, 8))

        ttk.Label(right, text="Gesture  ->  hotkey").pack(anchor="w")
        cols = ("gesture", "hotkey")
        self.bind_tree = ttk.Treeview(right, columns=cols, show="headings", height=7, selectmode="browse")
        self.bind_tree.heading("gesture", text="Gesture / event")
        self.bind_tree.heading("hotkey", text="Hotkey")
        self.bind_tree.column("gesture", width=200)
        self.bind_tree.column("hotkey", width=140)
        self.bind_tree.pack(fill="both", expand=True)
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(8, 0))
        self.bind_event_var = tk.StringVar(value=GESTURE_EVENTS[0])
        ttk.Combobox(row, textvariable=self.bind_event_var, values=list(GESTURE_EVENTS), width=22).pack(side="left")
        ttk.Label(row, text=" -> ").pack(side="left")
        self.bind_key_var = tk.StringVar()
        key_entry = ttk.Entry(row, textvariable=self.bind_key_var, width=14)
        key_entry.pack(side="left")
        key_entry.bind("<Return>", lambda _e: self.on_bind())
        ttk.Button(row, text="Bind", command=self.on_bind).pack(side="left", padx=6)
        ttk.Button(row, text="Unbind selected", command=self.on_unbind).pack(side="left")
        ttk.Label(right, text="Hotkeys: ctrl+t, alt+left, ctrl+plus ...  press:enter  type:hello", foreground="#666666").pack(anchor="w", pady=(6, 0))
        self.app_now_var = tk.StringVar()
        ttk.Label(right, textvariable=self.app_now_var, foreground="#444444").pack(anchor="w", pady=(4, 0))

    def _selected_profile(self) -> str:
        sel = self.profile_list.curselection()
        return str(self.profile_list.get(sel[0])) if sel else ""

    def _fill_profiles(self, select: str = "") -> None:
        names = self.model.app_profile_names()
        self.profile_list.delete(0, "end")
        for n in names:
            self.profile_list.insert("end", n)
        if names:
            idx = names.index(select) if select in names else 0
            self.profile_list.selection_set(idx)
        self._show_profile()

    def _show_profile(self) -> None:
        name = self._selected_profile()
        self.match_var.set(self.model.app_match_text(name) if name else "")
        for iid in self.bind_tree.get_children():
            self.bind_tree.delete(iid)
        for event, key in (self.model.app_bindings(name) if name else {}).items():
            self.bind_tree.insert("", "end", iid=event, values=(event, key))

    def on_add_profile(self) -> None:
        name = self.new_profile_var.get().strip()
        problem = self.model.add_app_profile(name)
        self._say(problem)
        if not problem:
            self.new_profile_var.set("")
            self._fill_profiles(select=name)

    def on_remove_profile(self) -> None:
        name = self._selected_profile()
        if name:
            self._say(self.model.remove_app_profile(name))
            self._fill_profiles()

    def on_match_changed(self) -> None:
        name = self._selected_profile()
        if name:
            self._say(self.model.set_app_match(name, self.match_var.get()))

    def on_bind(self) -> None:
        name = self._selected_profile()
        if not name:
            self._say("Add an app first (type its name, e.g. chrome, then Add).")
            return
        problem = self.model.set_app_binding(name, self.bind_event_var.get(), self.bind_key_var.get())
        self._say(problem)
        if not problem:
            self.bind_key_var.set("")
            self._show_profile()

    def on_unbind(self) -> None:
        name, sel = self._selected_profile(), self.bind_tree.selection()
        if name and sel:
            self._say(self.model.remove_app_binding(name, sel[0]))
            self._show_profile()

    def on_pick_window(self) -> None:
        """Fill the pattern with whatever window has focus 3 seconds from now (switch to the program meanwhile)."""
        self._say("Switch to the program now... reading its name in 3 seconds.")
        self.root.after(3000, self._pick_window_now)

    def _pick_window_now(self) -> None:
        app, title = self.model.active_window()
        if not app and not title:
            self._say("Could not read the active window on this system; type the app name instead.")
            return
        self.app_now_var.set(f"Active window: {app or '?'} - {title}")
        if app and self._selected_profile():
            self.match_var.set(app)
            self.on_match_changed()
            self._say(f"Matching {app!r}.")

    # ================================================================== footer
    def _build_footer(self, parent: Any) -> None:
        tk, ttk = self.tk, self.ttk
        foot = ttk.Frame(parent)
        foot.pack(fill="x", pady=(10, 0))
        self.save_btn = ttk.Button(foot, text="Save Profile", command=self.on_save)
        self.save_btn.pack(side="left")
        self.message_var = tk.StringVar(value=self.model.load_error)
        ttk.Label(foot, textvariable=self.message_var, wraplength=420, justify="left").pack(side="left", padx=12)

    def on_save(self) -> None:
        try:
            path = self.model.save_profile()
        except (OSError, ValueError) as exc:
            self._say(f"Could not save: {exc}")
            return
        note = " (API key stored in plain text)" if self.model.save_api_key and self.model.api_key else ""
        self._say(f"Saved to {path.resolve()}{note}")

    def _say(self, text: str) -> None:
        self.message_var.set(text)

    # ================================================================ engine
    def on_start(self) -> None:
        self._say(self.model.start())

    def on_stop(self) -> None:
        self.model.stop()

    def on_pause(self) -> None:
        self.model.runner.toggle_pause()

    # ================================================================ syncing
    def refresh_from_model(self) -> None:
        """Copy every setting from the model into the widgets (used at start-up and after loading / training)."""
        m = self.model
        self._busy_setting = True
        try:
            for name, var in self.flag_vars.items():
                var.set(m.get_flag(name))
            for name, var in self.slider_vars.items():
                var.set(m.get_value(name))
                self._on_slider(name, m.get_value(name))
            self.onnx_path_var.set(m.cfg.onnx.model_path)
            self.provider_var.set(m.provider.label)
            self.url_var.set(m.cfg.llm.base_url or m.provider.base_url)
            self.model_var.set(m.cfg.llm.model or m.provider.default_model)
            self.key_var.set(m.api_key)
            self.save_key_var.set(m.save_api_key)
            self.camera_var.set(str(m.cfg.camera.source))
            self.ws_port_var.set(str(m.cfg.websocket.port))
            self.ws_token_var.set(m.cfg.websocket.token)
            self.builtin_var.set(m.builtin_label())
            self.gguf_var.set(m.cfg.llm.model_path)
        finally:
            self._busy_setting = False
        self._show_llm_section()
        self._fill_profiles()
        # the Base URL / model shown are defaults when the config left them empty: make that explicit
        m.cfg.llm.base_url = self.url_var.get().strip()
        m.cfg.llm.model = self.model_var.get().strip()

    def _tick(self) -> None:
        status = self.model.status
        self.status_var.set(status)
        self.status_dot.itemconfigure(self._dot, fill=STATUS_COLORS.get(status, STATUS_COLORS["Stopped"]))
        alive = self.model.runner.alive
        self.start_btn.state(["disabled"] if alive else ["!disabled"])
        self.stop_btn.state(["!disabled"] if alive else ["disabled"])
        self.pause_btn.state(["!disabled"] if status in ("Running", "Paused") else ["disabled"])
        self.fps_var.set(f"{self.model.runner.fps:.0f} FPS" if status in ("Running", "Paused") else "")
        self.error_var.set(self.model.runner.error)
        errors = self.model.sensor_errors
        self.sensor_var.set("\n".join(f"{k}: {v}" for k, v in errors.items()))
        self._poll_llm_status()
        self.restart_var.set("Some changes (HUD, ONNX, LLM, camera) take effect after Stop, then Start." if self.model.restart_required else "")
        if self._test_result is not None:
            result, self._test_result = self._test_result, None
            self._test_running = False
            self.test_btn.state(["!disabled"])
            self._set_badge("ok" if result.ok else "fail", "connected" if result.ok else "failed", result.message)
        self._after_id = self.root.after(self.poll_ms, self._tick)

    def _poll_llm_status(self) -> None:
        if self._load_result is not None:
            result, self._load_result = self._load_result, None
            self._load_running = False
            self.load_btn.state(["!disabled"])
            self.load_status_var.set(result.message)
        state, message, progress = self.model.builtin_status()
        if message and self.model.cfg.llm.provider == "builtin" and (self._load_running or state != "idle"):
            self.load_status_var.set(message)
        self.load_bar.configure(value=100 * progress if progress is not None else 0)

    def close(self) -> None:
        for after_id in (self._after_id, self._live_after_id):
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except Exception:  # pragma: no cover - already gone
                    pass
        self.model.stop()
        self.root.destroy()


class _SubprocessDialog:
    """A small window that collects a few fields, runs ``open-ai-hci record|train`` and shows its output."""

    def __init__(self, panel: ControlPanel, title: str, *, fields: list[tuple[str, str]], build: Any, run_label: str, on_success: Any = None) -> None:
        tk, ttk = panel.tk, panel.ttk
        self.panel, self.build, self.on_success = panel, build, on_success
        self.proc: Any = None
        self.win = tk.Toplevel(panel.root)
        self.win.title(title)
        self.win.transient(panel.root)
        frame = ttk.Frame(self.win, padding=12)
        frame.pack(fill="both", expand=True)
        self.vars = []
        for i, (label, default) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=3)
            var = tk.StringVar(value=default)
            ttk.Entry(frame, textvariable=var, width=40).grid(row=i, column=1, sticky="ew", padx=8)
            self.vars.append(var)
        frame.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(frame, text=run_label, command=self.run)
        self.run_btn.grid(row=len(fields), column=1, sticky="w", padx=8, pady=8)
        self.log = tk.Text(frame, height=12, width=64, state="disabled", wrap="word")
        self.log.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="nsew")
        frame.rowconfigure(len(fields) + 1, weight=1)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

    def _write(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def run(self) -> None:
        values = [v.get().strip() for v in self.vars]
        try:
            argv = self.build(values)
        except ValueError as exc:
            self._write(f"{exc}\n")
            return
        try:
            self.proc = self.panel.model.launch(argv)
        except OSError as exc:
            self._write(f"Could not start: {exc}\n")
            return
        self.run_btn.state(["disabled"])
        self._write("$ " + " ".join(argv[2:]) + "\n")
        self._lines: list[str] = []
        threading.Thread(target=self._pump, daemon=True).start()
        self._poll(values)

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self._lines.append(line)

    def _poll(self, values: list[str]) -> None:
        if self._lines:
            chunk, self._lines[:] = "".join(self._lines), []
            self._write(chunk)
        code = self.proc.poll()
        if code is None:
            self.win.after(200, lambda: self._poll(values))
            return
        self.win.after(300, lambda: self._finish(code, values))

    def _finish(self, code: int, values: list[str]) -> None:
        if self._lines:
            self._write("".join(self._lines))
            self._lines.clear()
        self.run_btn.state(["!disabled"])
        self._write(f"\nFinished (exit code {code}).\n")
        if code == 0 and self.on_success is not None:
            self.on_success(values)
            self._write("The model is now selected in the panel.\n")

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.win.destroy()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``open-ai-hci gui``."""
    parser = argparse.ArgumentParser(prog="open-ai-hci gui", description="Desktop control panel for open-ai-hci.")
    parser.add_argument("--config", default="config.yaml", help="profile to load and save (default: config.yaml)")
    parser.add_argument("--autostart", action="store_true", help="start the engine immediately")
    args = parser.parse_args(argv)
    if not tkinter_available():
        print(
            "error: tkinter is not available in this Python.\n"
            "  Windows / macOS (python.org installer): re-run the installer and tick 'tcl/tk and IDLE'.\n"
            "  Debian / Ubuntu: sudo apt install python3-tk\n"
            "  Fedora: sudo dnf install python3-tkinter",
            file=sys.stderr,
        )
        return 1
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a window ({exc}). Is a display available?", file=sys.stderr)
        return 1
    panel = ControlPanel(root, ControlPanelModel(config_path=Path(args.config)))
    if args.autostart:
        panel.on_start()
    root.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
