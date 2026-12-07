"""The desktop control panel's logic, with no GUI toolkit in sight.

:class:`ControlPanelModel` owns the :class:`~open_ai_hci.config.HCIConfig` being edited, maps the panel's
checkboxes / sliders / text fields onto it, applies changes to a running engine, saves ``config.yaml`` and tests the LLM
connection. :class:`EngineRunner` runs the engine on a background thread and reports ``Running`` / ``Paused`` /
``Stopped``. ``gui.py`` is only the thin tkinter skin on top, so everything here is unit-tested without a display.
"""
from __future__ import annotations

import copy
import logging
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import BUILTIN_MODELS, LLM_PROVIDER_DEFAULTS, HCIConfig
from ..processors.ai.llm_router import (
    BuiltinProvider,
    ConnectionResult,
    LLMError,
    LLMRouter,
    check_connection,
    make_provider,
)
from .overlay import OverlayOptions, render_live_frame

__all__ = [
    "ProviderChoice",
    "PROVIDERS",
    "FLAGS",
    "SLIDERS",
    "BUILTIN_CHOICES",
    "BUILTIN_PROVIDER_LABEL",
    "GESTURE_EVENTS",
    "LiveFeed",
    "EngineRunner",
    "ControlPanelModel",
    "provider_by_label",
    "provider_by_key",
]

logger = logging.getLogger("open_ai_hci")


# ------------------------------------------------------------------------------- providers
@dataclass(frozen=True)
class ProviderChoice:
    """One entry of the LLM provider dropdown."""

    label: str
    key: str  # LLMConfig.provider
    base_url: str  # auto-filled into the Base URL field ("" = the user types one)
    default_model: str
    cloud: bool


def _choice(label: str, key: str, *, cloud: bool, fill_url: bool = True) -> ProviderChoice:
    d = LLM_PROVIDER_DEFAULTS[key]
    return ProviderChoice(label, key, d["base_url"] if fill_url else "", d["model"], cloud)


BUILTIN_PROVIDER_LABEL = "Built-in Offline Micro-LLM (No external app)"

PROVIDERS: tuple[ProviderChoice, ...] = (
    _choice(BUILTIN_PROVIDER_LABEL, "builtin", cloud=False, fill_url=False),
    _choice("Ollama (Local)", "ollama", cloud=False),
    _choice("LM Studio (Local)", "lmstudio", cloud=False),
    _choice("Custom OpenAI-Compatible URL", "openai_compatible", cloud=False, fill_url=False),
    _choice("OpenAI (Cloud)", "openai", cloud=True),
    _choice("Anthropic (Cloud)", "anthropic", cloud=True),
    _choice("Google Gemini (Cloud)", "gemini", cloud=True),
)


#: Model-size dropdown of the built-in provider: (label, ``llm.model`` key).
BUILTIN_CHOICES: tuple[tuple[str, str], ...] = (
    ("Qwen2.5-0.5B (Fast, ~400MB)", "qwen2.5-0.5b"),
    ("Qwen2.5-1.5B (Smarter, ~980MB)", "qwen2.5-1.5b"),
    ("Custom .gguf file...", "custom"),
)

#: Events a per-app profile can bind to a hotkey (the GUI's drop-down; any other event name can be typed).
GESTURE_EVENTS: tuple[str, ...] = (
    "pinch_start", "pinch_end", "right_click", "drag_start", "scroll_start",
    "left_hand_pinch_start", "right_hand_pinch_start", "zoom_in", "zoom_out", "zoom_start",
    "head_flick_left", "head_flick_right", "blink", "control_paused", "control_resumed",
)


def provider_by_label(label: str) -> ProviderChoice:
    for p in PROVIDERS:
        if p.label == label:
            return p
    raise KeyError(f"Unknown provider label {label!r}")


def provider_by_key(key: str) -> ProviderChoice:
    for p in PROVIDERS:
        if p.key == key:
            return p
    raise KeyError(f"Unknown provider {key!r}")


# ------------------------------------------------------------------------ checkboxes / sliders
#: Check-box name -> human label. Their getters / setters are in :class:`ControlPanelModel`.
FLAGS: dict[str, str] = {
    "hand_cursor": "Hand Cursor",
    "left_click": "Pinch Left-Click",
    "right_pinch": "Middle-Pinch Right-Click",
    "palm_pause": "Open-Palm Pause Toggle",
    "hud": "Diagnostic HUD overlay",
    "onnx_enabled": "Use custom ONNX gesture model",
    "llm_enabled": "Enable LLM intent router",
    "two_hand": "Two-hand gestures (pinch-zoom, two-fist pause)",
    "apps_enabled": "Switch gesture profiles per application",
    "websocket": "WebSocket Bridge (Unity / web)",
    "dwell": "Dwell click (hold the cursor still to click)",
    "audit": "Keep an audit log of clicks, keys and intents",
    "show_hands": "Show Left/Right Hands",
    "show_pose": "Show All Body Joints (Pose)",
    "show_objects": "Detect Background Objects",
    "show_cursor": "Cursor target & pinch status",
}

#: Slider name -> (label, minimum, maximum, resolution)
SLIDERS: dict[str, tuple[str, float, float, float]] = {
    "smoothing": ("Cursor Smoothing (EMA factor; lower = smoother but slower)", 0.05, 0.80, 0.01),
    "pinch": ("Pinch Threshold (px at 1280 wide)", 20.0, 80.0, 1.0),
    "onnx_confidence": ("Model confidence threshold", 0.50, 0.95, 0.01),
    "dwell_time": ("Dwell time before the click (seconds)", 0.4, 3.0, 0.1),
}


# ------------------------------------------------------------------------------- live camera
class LiveFeed:
    """The newest annotated camera frame, for the GUI's **Live Camera View**.

    ``attach(engine)`` subscribes to the engine's ``frame`` event, so frames are only rendered (and the engine only
    emits them) while a view is open. Drawing happens on the engine thread, on a copy, limited to ``max_hz`` frames
    per second and shrunk to ``max_width``; the GUI thread just picks up :meth:`latest`.
    """

    def __init__(self, options: OverlayOptions | None = None, *, max_width: int = 640, max_hz: float = 20.0) -> None:
        self.options = options or OverlayOptions()
        self.max_width = max_width
        self.max_hz = max_hz
        self._lock = threading.Lock()
        self._frame: Any = None
        self._serial = 0
        self._last = 0.0
        self._engine: Any = None
        self.info = ""

    @property
    def attached(self) -> bool:
        return self._engine is not None

    def attach(self, engine: Any) -> None:
        if self._engine is engine:
            return
        self.detach()
        self._engine = engine
        engine.bus.on("frame", self._on_frame)

    def detach(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.bus.off("frame", self._on_frame)
            except Exception:  # pragma: no cover - engine already torn down
                pass
        with self._lock:
            self._frame = None
        self.info = ""

    def _on_frame(self, event: Any) -> None:
        ctx = event.ctx
        if self.max_hz and ctx.timestamp - self._last < 1.0 / self.max_hz:
            return
        self._last = ctx.timestamp
        img = render_live_frame(ctx, self.options, self.max_width)
        sides = sorted({h.handedness[:1] for h in ctx.hands if h.handedness})
        self.info = (
            f"hands: {len(ctx.hands)}{' (' + '+'.join(sides) + ')' if sides else ''}   pose: {len(ctx.poses)}"
            f"   objects: {len(ctx.objects)}   {ctx.extras.get('fps', 0) or 0:.0f} FPS"
        )
        with self._lock:
            self._frame = img
            self._serial += 1

    def latest(self) -> tuple[int, Any]:
        """``(serial, BGR image or None)``; the serial grows with every new frame so callers can skip repeats."""
        with self._lock:
            return self._serial, self._frame


# --------------------------------------------------------------------------------- runner
class EngineRunner:
    """Runs an :class:`~open_ai_hci.engine.HCIEngine` on a background thread.

    Args:
        factory: ``callable(config) -> engine`` (default: build a real :class:`HCIEngine`). Tests inject fakes.
    """

    def __init__(self, factory: Callable[[HCIConfig], Any] | None = None) -> None:
        self._factory = factory or _default_factory
        self.engine: Any = None
        self._thread: threading.Thread | None = None
        self.error = ""
        self._lock = threading.Lock()

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def status(self) -> str:
        """``"Running"``, ``"Paused"``, ``"Stopped"`` (or ``"Starting"`` while the camera opens)."""
        if not self.alive or self.engine is None:
            return "Stopped"
        if not getattr(self.engine, "running", False):
            return "Starting"
        return "Paused" if self.engine.paused else "Running"

    @property
    def fps(self) -> float:
        return float(self.engine.fps) if self.alive and self.engine is not None else 0.0

    def start(self, config: HCIConfig, show_hud: bool = False) -> None:
        """Build an engine from ``config`` and run it. Raises ``RuntimeError`` if already running."""
        with self._lock:
            if self.alive:
                raise RuntimeError("The engine is already running")
            self.error = ""
            self.engine = self._factory(config)
            self._thread = threading.Thread(target=self._run, args=(show_hud,), name="open-ai-hci-gui-engine", daemon=True)
            self._thread.start()

    def _run(self, show_hud: bool) -> None:
        engine = self.engine
        try:
            engine.run(show_hud=show_hud)
        except Exception as exc:  # camera missing, model download blocked, no display ...
            self.error = f"{type(exc).__name__}: {exc}".splitlines()[0]
            logger.warning("Engine stopped with an error: %s", exc)
            try:
                engine.close()
            except Exception:  # pragma: no cover - best effort
                pass

    def stop(self, timeout: float = 5.0) -> None:
        """Ask the loop to finish and wait for it (the engine releases the camera and any held mouse button)."""
        engine, thread = self.engine, self._thread
        if engine is not None:
            engine.stop()
        if thread is not None and thread.is_alive():
            thread.join(timeout)

    def apply(self, config: HCIConfig) -> None:
        if self.alive and self.engine is not None:
            self.engine.apply_config(config)

    def toggle_pause(self) -> None:
        if self.alive and self.engine is not None:
            self.engine.toggle_pause()


def _default_factory(config: HCIConfig) -> Any:
    from ..engine import HCIEngine

    return HCIEngine(config)


# ---------------------------------------------------------------------------------- model
_LABEL_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,39}$")
_PROFILE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,39}$")


class ControlPanelModel:
    """What the control panel edits and does.

    Args:
        config: Starting configuration (default: loaded from ``config_path`` if it exists, else the defaults).
        config_path: Where :meth:`save_profile` writes (``config.yaml``).
        runner: Engine runner (tests inject a fake one).
        http / env: Injection points for :func:`check_connection` (mocked network in tests).
        builtin: ``llama_factory`` / ``fetch`` / ``cache`` for the built-in model (a fake llama in tests).
    """

    def __init__(
        self,
        config: HCIConfig | None = None,
        config_path: str | Path = "config.yaml",
        *,
        runner: EngineRunner | None = None,
        http: Any = None,
        env: Mapping[str, str] | None = None,
        builtin: Mapping[str, Any] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.load_error = ""
        if config is None:
            config = self._load_existing()
        self.cfg: HCIConfig = config
        self.runner = runner or EngineRunner()
        self._http, self._env = http, env
        self._builtin_kwargs: dict[str, Any] = dict(builtin or {})  # llama_factory / fetch / cache (tests)
        self.api_key = self.cfg.llm.api_key  # lives in memory; only written to disk if the user opts in
        self.save_api_key = bool(self.cfg.llm.api_key)
        self._started_with: tuple[Any, ...] | None = None
        self.last_message = ""
        self.live = LiveFeed(OverlayOptions(pose=self.cfg.pose.enabled, objects=self.cfg.object.enabled))
        self._base_max_hands = self.cfg.hand.max_hands
        self._builtin_provider: BuiltinProvider | None = None
        self._llm_status = ("idle", "", None)  # (state, message, progress 0..1) of a GUI-driven download / load

    def _load_existing(self) -> HCIConfig:
        if self.config_path.is_file():
            try:
                return HCIConfig.load(self.config_path)
            except Exception as exc:  # a corrupt file must not stop the panel from opening
                self.load_error = f"Could not read {self.config_path.name}: {exc}"
                logger.warning(self.load_error)
        return HCIConfig()

    # ------------------------------------------------------------------ checkboxes
    def get_flag(self, name: str) -> bool:
        c = self.cfg
        if name == "hand_cursor":
            return c.mouse.move_cursor
        if name == "left_click":
            return c.mouse.left_click_on_pinch
        if name == "right_pinch":
            return c.hand.right_pinch_enabled and c.mouse.right_click_on_pinch
        if name == "palm_pause":
            return c.hand.pause_gesture != "none"
        if name == "hud":
            return c.hud.enabled
        if name == "onnx_enabled":
            return c.onnx.enabled
        if name == "llm_enabled":
            return c.llm.enabled
        if name == "two_hand":
            return c.hand.two_hand_enabled
        if name == "apps_enabled":
            return c.apps.enabled
        if name == "websocket":
            return c.websocket.enabled
        if name == "dwell":
            return c.dwell.enabled
        if name == "audit":
            return c.audit.enabled
        if name == "show_hands":
            return self.live.options.left_hand and self.live.options.right_hand
        if name == "show_pose":
            return c.pose.enabled
        if name == "show_objects":
            return c.object.enabled
        if name == "show_cursor":
            return self.live.options.cursor
        raise KeyError(name)

    def set_flag(self, name: str, value: bool) -> str:
        """Change a check box. Returns an error message (empty when fine) and applies it to a running engine."""
        c, value = self.cfg, bool(value)
        if name == "hand_cursor":
            c.mouse.move_cursor = value
        elif name == "left_click":
            c.mouse.left_click_on_pinch = value
        elif name == "right_pinch":
            c.hand.right_pinch_enabled = c.mouse.right_click_on_pinch = value
        elif name == "palm_pause":
            c.hand.pause_gesture = ("open_palm" if c.hand.pause_gesture == "none" else c.hand.pause_gesture) if value else "none"
        elif name == "hud":
            c.hud.enabled = value
        elif name == "onnx_enabled":
            c.onnx.enabled = value
        elif name == "llm_enabled":
            c.llm.enabled = value
        elif name == "two_hand":
            c.hand.two_hand_enabled = value
        elif name == "apps_enabled":
            c.apps.enabled = value
        elif name == "websocket":
            c.websocket.enabled = value
        elif name == "dwell":
            c.dwell.enabled = value
        elif name == "audit":
            c.audit.enabled = value
        elif name == "show_hands":
            self.live.options.left_hand = self.live.options.right_hand = value
            # seeing both hands needs both tracked: switch it on with the overlay, back to the user's value with it
            c.hand.max_hands = max(c.hand.max_hands, 2) if value else self._base_max_hands
        elif name == "show_pose":
            self.live.options.pose = c.pose.enabled = value
        elif name == "show_objects":
            self.live.options.objects = c.object.enabled = value
        elif name == "show_cursor":
            self.live.options.cursor = value
            return ""
        else:
            raise KeyError(name)
        return self.apply_live()

    # ---------------------------------------------------------------------- sliders
    def get_value(self, name: str) -> float:
        c = self.cfg
        if name == "smoothing":
            return c.smoothing.alpha
        if name == "pinch":
            return c.hand.pinch_threshold_px
        if name == "onnx_confidence":
            return c.onnx.min_confidence
        if name == "dwell_time":
            return c.dwell.dwell_s
        raise KeyError(name)

    def set_value(self, name: str, value: float) -> str:
        """Set a slider value (clamped to its range) and apply it live."""
        _, lo, hi, step = SLIDERS[name]
        value = round(min(max(float(value), lo), hi) / step) * step
        value = round(value, 4)
        c = self.cfg
        if name == "smoothing":
            c.smoothing.kind, c.smoothing.alpha = "ema", value  # the slider is the EMA factor
        elif name == "pinch":
            c.hand.pinch_threshold_px = c.hand.right_pinch_threshold_px = value
        elif name == "onnx_confidence":
            c.onnx.min_confidence = value
        elif name == "dwell_time":
            c.dwell.dwell_s = value
        return self.apply_live()

    # ------------------------------------------------------------------ text fields
    @property
    def provider(self) -> ProviderChoice:
        return provider_by_key(self.cfg.llm.provider)

    def set_provider(self, label: str) -> tuple[str, str]:
        """Pick a provider from the dropdown. Auto-fills the base URL and model unless the user typed their own.

        Returns the ``(base_url, model)`` now in the config so the panel can refresh its fields.
        """
        new = provider_by_label(label)
        llm = self.cfg.llm
        known_urls = {p.base_url for p in PROVIDERS} | {""}
        known_models = {p.default_model for p in PROVIDERS} | set(BUILTIN_MODELS) | {"custom", ""}
        if llm.base_url.strip() in known_urls:
            llm.base_url = new.base_url
        if llm.model.strip() in known_models:
            llm.model = new.default_model
        llm.provider = new.key
        self.apply_live()
        return llm.base_url, llm.model

    def set_text(self, name: str, value: str) -> str:
        """``base_url`` / ``model`` / ``api_key`` / ``onnx_path`` text fields."""
        value = value.strip() if name != "api_key" else value
        if name == "base_url":
            self.cfg.llm.base_url = value
        elif name == "model":
            self.cfg.llm.model = value
        elif name == "api_key":
            self.api_key = value
        elif name == "onnx_path":
            self.cfg.onnx.model_path = value
        elif name == "model_path":
            self.cfg.llm.model_path = value
            if value and self.cfg.llm.provider == "builtin":
                self.cfg.llm.model = "custom"
        elif name == "ws_port":
            try:
                port = int(value)
            except ValueError:
                return "The WebSocket port must be a number (1024-65535)."
            if not 1 <= port <= 65535:
                return "The WebSocket port must be between 1 and 65535."
            self.cfg.websocket.port = port
        elif name == "ws_token":
            self.cfg.websocket.token = value
        else:
            raise KeyError(name)
        return self.apply_live()

    def set_camera(self, source: str) -> None:
        """Camera index or video file / stream URL (applies on the next Start)."""
        source = source.strip()
        self.cfg.camera.source = int(source) if source.isdigit() else (source or 0)

    # --------------------------------------------------------------- runtime config
    def runtime_config(self) -> HCIConfig:
        """A validated copy for the engine: includes the API key typed into the (masked) field."""
        cfg = copy.deepcopy(self.cfg)
        cfg.llm.api_key = self.api_key
        return cfg.validate()

    def apply_live(self) -> str:
        """Push the current settings to a running engine. Returns an error message or ``""``."""
        try:
            self.runtime_config()
        except ValueError as exc:
            return str(exc).replace("Invalid HCIConfig:\n  - ", "")
        self.runner.apply(self.runtime_config())
        return ""

    def _structure(self) -> tuple[Any, ...]:
        c = self.cfg
        return (c.onnx.enabled, c.onnx.model_path, c.llm.enabled, c.voice.enabled, c.hud.enabled, c.camera.source,
                c.face.active, c.hand.enabled, c.apps.enabled, c.websocket.enabled, c.websocket.port, c.websocket.host, c.websocket.token, c.audit.enabled)

    @property
    def restart_required(self) -> bool:
        """``True`` when a setting that is only read at start-up changed while the engine runs."""
        return self.runner.alive and self._started_with is not None and self._structure() != self._started_with

    # ---------------------------------------------------------------------- engine
    @property
    def hud_supported(self) -> bool:
        """OpenCV windows must live on the main thread on macOS, which the GUI's engine thread is not."""
        return sys.platform != "darwin"

    def start(self) -> str:
        """Start the engine from the current settings. Returns an error message or ``""``."""
        if self.runner.alive:
            return "The engine is already running."
        try:
            cfg = self.runtime_config()
        except ValueError as exc:
            return str(exc)
        self._started_with = self._structure()
        self.runner.start(cfg, show_hud=cfg.hud.enabled and self.hud_supported)
        return ""

    def stop(self) -> None:
        self.live.detach()
        self.runner.stop()
        self._started_with = None
        self.close_builtin()

    def sync_live_feed(self, active: bool) -> None:
        """Attach the live view to the running engine while its tab is open (and detach otherwise)."""
        engine = self.runner.engine if self.runner.alive else None
        if active and engine is not None:
            self.live.attach(engine)
        else:
            self.live.detach()

    @property
    def sensor_errors(self) -> dict[str, str]:
        """Optional sensors (pose, object, face) that could not start, with the reason (e.g. no network for the model download)."""
        engine = self.runner.engine if self.runner.alive else None
        return dict(getattr(engine, "sensor_errors", {}) or {})

    @property
    def status(self) -> str:
        return self.runner.status

    # ------------------------------------------------------------------ profiles
    def save_profile(self, path: str | Path | None = None) -> Path:
        """Write every vision, ONNX, LLM and mouse setting to ``config.yaml``.

        The API key is **not** written unless ``save_api_key`` is set (prefer the ``OPENAI_API_KEY`` /
        ``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` environment variables).
        """
        cfg = copy.deepcopy(self.cfg)
        cfg.llm.api_key = self.api_key if self.save_api_key else ""
        cfg.validate()
        target = Path(path) if path is not None else self.config_path
        saved = cfg.save(target)
        self.config_path = saved
        return saved

    # ------------------------------------------------------------------------- LLM
    def test_connection(self) -> ConnectionResult:
        """Contact the configured provider (blocking; the GUI calls it from a worker thread).

        For the built-in model the provider created by *Download / Load Model* is reused, so the model is not loaded twice.
        """
        try:
            cfg = self.runtime_config()
        except ValueError as exc:
            return ConnectionResult(False, str(exc), self.cfg.llm.provider, self.cfg.llm.model)
        if cfg.llm.provider == "builtin":
            return self._test_builtin(cfg)
        return check_connection(cfg.llm, http=self._http, env=self._env)

    # ----------------------------------------------------------- built-in offline model
    def builtin_label(self) -> str:
        """Dropdown label of the selected built-in model size."""
        llm = self.cfg.llm
        key = "custom" if llm.model_path.strip() else (llm.model.strip() or "qwen2.5-0.5b")
        return next((label for label, k in BUILTIN_CHOICES if k == key), BUILTIN_CHOICES[0][0])

    def set_builtin_model(self, label: str) -> str:
        """Pick a size from the dropdown. ``Custom .gguf file...`` keeps whatever path is set (an error asks for one)."""
        key = dict(BUILTIN_CHOICES).get(label)
        if key is None:
            raise KeyError(label)
        self.cfg.llm.model = key
        if key != "custom":
            self.cfg.llm.model_path = ""
        self.close_builtin()  # another model: the cached provider is stale
        self.apply_live()
        if key == "custom" and not self.cfg.llm.model_path.strip():
            return "Choose a .gguf file for the custom model."
        return ""

    def close_builtin(self) -> None:
        provider, self._builtin_provider = self._builtin_provider, None
        if provider is not None:
            provider.close()

    def _builtin_for(self, cfg: HCIConfig) -> BuiltinProvider:
        """The cached built-in provider if it still matches ``cfg``, else a fresh one (closing the old)."""
        provider = self._builtin_provider
        want_model = cfg.llm.model.strip() or "qwen2.5-0.5b"
        if (
            provider is None or provider.model != want_model or provider.model_path != cfg.llm.model_path
            or provider.n_ctx != cfg.llm.n_ctx
        ):
            self.close_builtin()
            made = make_provider(cfg.llm, builtin=self._builtin_kwargs)
            assert isinstance(made, BuiltinProvider)
            self._builtin_provider = provider = made
        return provider

    def builtin_status(self) -> tuple[str, str, float | None]:
        """``(state, message, progress)`` for the status line: the running router's, else the GUI's own load."""
        engine = self.runner.engine if self.runner.alive else None
        router = engine.get(LLMRouter) if engine is not None else None
        if router is not None and router.status and isinstance(router.provider, BuiltinProvider):
            state = "ready" if router.provider.loaded else "loading"
            return state, router.status, 1.0 if state == "ready" else None
        return self._llm_status

    def download_builtin(self) -> ConnectionResult:
        """*Download / Load Model*: fetch the GGUF (first use) and load it. Blocking; run it from a worker thread.

        With the engine running and its router on the built-in provider, the router's own worker does the job
        (so the model is loaded exactly once) and this returns at once.
        """
        try:
            cfg = self.runtime_config()
        except ValueError as exc:
            return ConnectionResult(False, str(exc), "builtin", self.cfg.llm.model)
        if cfg.llm.provider != "builtin":
            return ConnectionResult(False, "Select the Built-in Offline Micro-LLM provider first.", cfg.llm.provider, cfg.llm.model)
        engine = self.runner.engine if self.runner.alive else None
        router = engine.get(LLMRouter) if engine is not None else None
        if router is not None and router.warm_up():
            return ConnectionResult(True, "Loading in the running engine (watch the status line).", "builtin", cfg.llm.model)
        try:
            provider = self._builtin_for(cfg)
        except LLMError as exc:  # llama-cpp-python missing
            self._llm_status = ("error", str(exc), None)
            return ConnectionResult(False, str(exc), "builtin", cfg.llm.model)
        last = [-1]

        def progress(done: int, total: int) -> None:
            if total > 0 and int(done * 20 / total) != last[0]:
                last[0] = int(done * 20 / total)
                self._llm_status = ("downloading", f"Downloading {provider.model}: {done * 100 // total}%", done / total)

        self._llm_status = ("downloading" if not provider.is_downloaded() else "loading",
                            f"{'Downloading' if not provider.is_downloaded() else 'Loading'} {provider.model}...", None)
        try:
            message = provider.ensure_ready(progress=progress)
        except LLMError as exc:
            self._llm_status = ("error", str(exc), None)
            return ConnectionResult(False, str(exc), "builtin", provider.model)
        self._llm_status = ("ready", message, 1.0)
        return ConnectionResult(True, message, "builtin", provider.model)

    def _test_builtin(self, cfg: HCIConfig) -> ConnectionResult:
        try:
            provider = self._builtin_for(cfg)
            return ConnectionResult(True, provider.ping(), "builtin", provider.model)
        except LLMError as exc:
            return ConnectionResult(False, str(exc), "builtin", cfg.llm.model)
        except Exception as exc:  # pragma: no cover - a broken llama build must not crash the GUI
            return ConnectionResult(False, f"{type(exc).__name__}: {exc}", "builtin", cfg.llm.model)

    # ------------------------------------------------------------------ app profiles
    def app_profile_names(self) -> list[str]:
        return list(self.cfg.apps.profiles)

    def app_profile(self, name: str) -> dict[str, Any]:
        return self.cfg.apps.profiles.get(name, {})

    def add_app_profile(self, name: str, match: str = "") -> str:
        """Create an empty profile for apps whose name / window title contains ``match`` (default: the profile name)."""
        name, match = name.strip(), match.strip()
        if not _PROFILE_RE.match(name):
            return "A profile name is 1-40 letters, digits, '_', '-' or '.' (e.g. chrome)."
        if name in self.cfg.apps.profiles:
            return f"The profile {name!r} already exists."
        entry: dict[str, Any] = {"bindings": {}}
        if match and match.lower() != name.lower():
            entry["match"] = match
        self.cfg.apps.profiles[name] = entry
        return self.apply_live()

    def remove_app_profile(self, name: str) -> str:
        self.cfg.apps.profiles.pop(name, None)
        if self.cfg.apps.default_profile == name:
            self.cfg.apps.default_profile = ""
        return self.apply_live()

    def set_app_match(self, name: str, match: str) -> str:
        prof = self.cfg.apps.profiles.get(name)
        if prof is None:
            return f"Unknown profile {name!r}."
        patterns = [m.strip() for m in match.split(",") if m.strip()]
        if not patterns or patterns == [name]:
            prof.pop("match", None)
        else:
            prof["match"] = patterns[0] if len(patterns) == 1 else patterns
        return self.apply_live()

    def app_match_text(self, name: str) -> str:
        raw = self.app_profile(name).get("match", name)
        return raw if isinstance(raw, str) else ", ".join(str(m) for m in raw)

    def set_app_binding(self, name: str, event: str, hotkey: str) -> str:
        """Bind a gesture event to a hotkey (``ctrl+t``, ``press:enter``, ``type:hello``) inside a profile."""
        from ..processors.app_context import parse_binding

        prof = self.cfg.apps.profiles.get(name)
        if prof is None:
            return "Select or add a profile first."
        event, hotkey = event.strip(), hotkey.strip()
        if not event:
            return "Choose a gesture."
        try:
            parse_binding(hotkey)
        except ValueError as exc:
            return f"Invalid hotkey: {exc}. Examples: ctrl+t, alt+left, press:enter."
        prof.setdefault("bindings", {})[event] = hotkey
        return self.apply_live()

    def remove_app_binding(self, name: str, event: str) -> str:
        prof = self.cfg.apps.profiles.get(name)
        if prof is not None:
            prof.get("bindings", {}).pop(event, None)
        return self.apply_live()

    def app_bindings(self, name: str) -> dict[str, str]:
        bindings = self.app_profile(name).get("bindings") or {}
        return {str(k): v if isinstance(v, str) else "+".join(v) for k, v in bindings.items()}

    @staticmethod
    def active_window() -> tuple[str, str]:
        """``(app, title)`` of the focused window (empty strings when unknown): lets the GUI fill in a profile's pattern."""
        from ..processors.app_context import get_active_window

        return get_active_window()

    def send_command(self, text: str) -> str:
        """Hand a typed command to the running engine's LLM router. Returns ``""`` on success, else a reason."""
        text = text.strip()
        if not text:
            return "Type a command first."
        engine = self.runner.engine if self.runner.alive else None
        router = engine.get(LLMRouter) if engine is not None else None
        if router is None:
            return "Start the engine with the LLM router enabled first."
        if not router.available:
            return router.unavailable_reason or "The LLM router is not available."
        return "" if router.submit(text, source="text") else "The model is busy; try again in a moment."

    # ------------------------------------------------------ record / train launchers
    def camera_busy_reason(self) -> str:
        return "Stop the engine first: the camera can only be used by one program at a time." if self.runner.alive else ""

    @staticmethod
    def record_command(label: str, samples: int = 150, out: str = "data/gestures.csv") -> list[str]:
        """argv for ``open-ai-hci record`` run with this Python. Raises ``ValueError`` for an unusable label / count."""
        if not _LABEL_RE.match(label or ""):
            raise ValueError("The label must be 1-40 letters, digits, '_' or '-' and not start with '-' (e.g. right_click).")
        if not 1 <= int(samples) <= 5000:
            raise ValueError("Samples must be between 1 and 5000.")
        return [sys.executable, "-m", "open_ai_hci", "record", "--label", label, "--samples", str(int(samples)), "--out", out]

    @staticmethod
    def train_command(data: str = "data/gestures.csv", out: str = "models/gestures.onnx") -> list[str]:
        if not data.strip() or not out.strip():
            raise ValueError("Choose the recording and the output file.")
        return [sys.executable, "-m", "open_ai_hci", "train", "--data", data, "--out", out]

    @staticmethod
    def launch(argv: list[str]) -> subprocess.Popen[str]:
        """Start a record / train subprocess with its output merged into one pipe (no shell involved)."""
        return subprocess.Popen(  # noqa: S603 - argv is built from validated parts, never through a shell
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )

    def adopt_trained_model(self, path: str | Path) -> None:
        """Point the ONNX settings at a freshly trained model and switch it on."""
        self.cfg.onnx.model_path = str(path)
        self.cfg.onnx.enabled = True
        self.apply_live()
