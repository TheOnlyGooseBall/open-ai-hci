"""Per-application automatic profile switching.

A tiny watcher polls the **active window** and publishes ``app_changed(app_name, window_title)``. Profiles
(``HCIConfig.apps.profiles``) map app patterns to *gesture -> hotkey* bindings and to temporary configuration
overrides, so the same gesture can do different things in different programs::

    apps:
      enabled: true
      profiles:
        chrome:                                  # the name doubles as the pattern when there is no "match"
          bindings:
            gesture_peace: alt+left              # peace sign = browser back
            zoom_in: ctrl+plus
        powerpnt:
          match: [powerpnt, powerpoint]
          bindings: {left_hand_pinch_start: right, right_hand_pinch_start: left}
        vlc:
          bindings: {pinch_start: space}         # pinch = play / pause
          overrides: {hand.pinch_threshold_px: 55}

How the active window is found (no extra dependency):

* **Windows**: stdlib ``ctypes`` (``user32`` / ``kernel32``): the foreground window's title and its executable name.
* **macOS**: ``osascript`` (System Events). The window title needs the Accessibility permission, the app name does not.
* **Linux (X11)**: ``xprop``, or ``xdotool`` when installed. Wayland does not expose the focused window, so the
  watcher reports nothing there (profiles are then simply never switched).

Polling happens on a background thread, never in the camera loop. All decisions are applied on the engine thread
from :meth:`AppContextProcessor.process`.

Events: ``app_changed`` (``app_name``, ``window_title``, ``previous``), ``app_profile_changed`` (``profile``, ``previous``,
``app_name``) and, for every binding that fires, an ``intent`` with ``origin="app_profile"`` which the OS keyboard action
executes.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from ..config import AppsConfig
from ..event_bus import Event
from ..types import FrameContext
from .base import BaseProcessor

__all__ = ["AppContextProcessor", "get_active_window", "match_profile", "parse_binding", "apply_overrides"]

logger = logging.getLogger("open_ai_hci")

#: ``probe() -> (app_name, window_title)``; empty strings when unknown.
ProbeFn = Callable[[], "tuple[str, str]"]

BINDING_COOLDOWN_S = 0.25  # the same binding cannot fire twice within this window


# ------------------------------------------------------------------- active window
def _windows_active_window() -> tuple[str, str]:  # pragma: no cover - exercised only on Windows
    import ctypes
    from ctypes import wintypes

    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32  # type: ignore[attr-defined]
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "", ""
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    app = ""
    handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if handle:
        try:
            size = wintypes.DWORD(1024)
            path = ctypes.create_unicode_buffer(size.value)
            if kernel32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
                app = path.value.replace("\\", "/").rsplit("/", 1)[-1]
                if app.lower().endswith(".exe"):
                    app = app[:-4]
        finally:
            kernel32.CloseHandle(handle)
    return app, buf.value


def _run(argv: list[str], timeout: float = 1.0) -> str:
    out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603 - fixed argv, no shell
    return out.stdout.strip() if out.returncode == 0 else ""


def _macos_active_window() -> tuple[str, str]:
    app = _run(["osascript", "-e", 'tell application "System Events" to get name of first application process whose frontmost is true'])
    title = _run(
        [
            "osascript", "-e",
            'tell application "System Events" to tell (first application process whose frontmost is true) to get name of front window',
        ]
    )
    return app, title


def _linux_active_window() -> tuple[str, str]:
    if shutil.which("xdotool"):
        title = _run(["xdotool", "getactivewindow", "getwindowname"])
        pid = _run(["xdotool", "getactivewindow", "getwindowpid"])
        app = ""
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/comm", encoding="utf-8") as fh:
                    app = fh.read().strip()
            except OSError:
                app = ""
        return app, title
    if shutil.which("xprop"):
        root = _run(["xprop", "-root", "_NET_ACTIVE_WINDOW"])
        match = re.search(r"(0x[0-9a-fA-F]+)", root)
        if not match or match.group(1) == "0x0":
            return "", ""
        info = _run(["xprop", "-id", match.group(1), "WM_CLASS", "_NET_WM_NAME"])
        klass = re.search(r'WM_CLASS\(STRING\)\s*=\s*"[^"]*",\s*"([^"]*)"', info)
        name = re.search(r'_NET_WM_NAME\(\w+\)\s*=\s*"(.*)"', info)
        return (klass.group(1) if klass else ""), (name.group(1) if name else "")
    return "", ""


def get_active_window() -> tuple[str, str]:
    """``(app_name, window_title)`` of the focused window, or ``("", "")`` when it cannot be determined.

    ``app_name`` is the executable name without extension on Windows (``"chrome"``, ``"Code"``, ``"POWERPNT"``),
    the application name on macOS, and the process / window class on Linux. Never raises.
    """
    try:
        if sys.platform == "win32":
            return _windows_active_window()
        if sys.platform == "darwin":
            return _macos_active_window()
        return _linux_active_window()
    except Exception as exc:  # missing tools, permissions, timeouts
        logger.debug("Active-window lookup failed: %s", exc)
        return "", ""


# ------------------------------------------------------------------------- profiles
def _patterns(name: str, profile: Mapping[str, Any]) -> list[str]:
    raw = profile.get("match", name)
    items = [raw] if isinstance(raw, str) else list(raw or [])
    return [str(p) for p in items if str(p).strip()]


def match_profile(app_name: str, window_title: str, apps: AppsConfig) -> str:
    """Name of the first profile whose pattern fits the app / window, else ``apps.default_profile`` (maybe ``""``).

    A pattern is a case-insensitive substring of the app name or window title; ``re:<regex>`` is a regular expression.
    """
    haystacks = [app_name.lower(), window_title.lower()]
    if not any(haystacks):
        return apps.default_profile
    for name, profile in apps.profiles.items():
        if not isinstance(profile, Mapping):
            continue
        for pattern in _patterns(name, profile):
            if pattern.lower().startswith("re:"):
                try:
                    rx = re.compile(pattern[3:], re.I)
                except re.error:
                    continue
                if any(rx.search(h) for h in haystacks):
                    return name
            elif any(pattern.lower() in h for h in haystacks):
                return name
    return apps.default_profile


def parse_binding(value: Any) -> tuple[str, dict[str, Any]]:
    """Turn a binding into an ``intent`` name + args.

    ``"ctrl+t"`` / ``["ctrl", "t"]`` -> hotkey; ``"press:enter"`` -> press; ``"type:hello"`` -> type text.

    Raises:
        ValueError: empty or unusable binding.
    """
    if isinstance(value, (list, tuple)):
        keys = [str(k).strip().lower() for k in value if str(k).strip()]
        if not keys:
            raise ValueError("empty hotkey")
        return "hotkey", {"keys": keys}
    text = str(value).strip()
    if text.lower().startswith("press:"):
        key = text[6:].strip().lower()
        if not key:
            raise ValueError("press: needs a key")
        return "press", {"key": key}
    if text.lower().startswith("type:"):
        typed = text[5:]
        if not typed:
            raise ValueError("type: needs text")
        return "type", {"text": typed}
    keys = [k.strip().lower() for k in text.split("+") if k.strip()]
    if not keys:
        raise ValueError("empty hotkey")
    return "hotkey", {"keys": keys}


def apply_overrides(config: Any, overrides: Mapping[str, Any], base: dict[str, Any]) -> list[str]:
    """Set dotted config paths (``"hand.pinch_threshold_px": 55``) on ``config``.

    The previous value of every path is remembered in ``base`` (first write wins) so it can be restored.
    Returns the paths that could not be applied (unknown field).
    """
    skipped: list[str] = []
    for path, value in overrides.items():
        *parents, leaf = str(path).split(".")
        target = config
        try:
            for part in parents:
                target = getattr(target, part)
            if not hasattr(target, leaf):
                raise AttributeError(leaf)
        except AttributeError:
            skipped.append(str(path))
            continue
        base.setdefault(str(path), getattr(target, leaf))
        setattr(target, leaf, value)
    return skipped


# ------------------------------------------------------------------------ processor
class AppContextProcessor(BaseProcessor):
    """Watches the active window and switches gesture profiles.

    Args:
        config: Overrides ``engine.config.apps``.
        probe: ``callable() -> (app_name, window_title)``; default :func:`get_active_window`. Tests inject fakes.
        threaded: Poll on a background thread (default). ``False`` polls from :meth:`process` at ``poll_s`` intervals,
            which is only useful in tests.
    """

    name = "app_context"

    def __init__(self, config: AppsConfig | None = None, *, probe: ProbeFn | None = None, threaded: bool = True) -> None:
        self._cfg = config
        self._probe: ProbeFn = probe or get_active_window
        self._threaded = threaded
        self._latest: tuple[str, str] = ("", "")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_poll = 0.0
        self.app_name = ""
        self.window_title = ""
        self.profile = ""
        self._base: dict[str, Any] = {}
        self._subscribed_events: set[str] = set()
        self._last_fired: dict[str, float] = {}
        self._applying = False  # True while we change the config ourselves (apply_config calls reconfigure back)

    @property
    def cfg(self) -> AppsConfig:
        if self._cfg is not None:
            return self._cfg
        return self.engine.config.apps if self.engine is not None else AppsConfig()

    # ------------------------------------------------------------------ lifecycle
    def setup(self) -> None:
        self._stop.clear()
        self._resubscribe()
        if self._threaded and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._poll_loop, name="open-ai-hci-app-context", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=1.5)
        self._unsubscribe()
        self._restore_overrides()

    def reconfigure(self) -> None:
        """The configuration object was replaced (GUI edit): re-subscribe and re-apply the current profile's overrides."""
        if self._applying:
            return
        self._base.clear()  # whatever the config holds now counts as the user's own values
        self._resubscribe()
        self._apply_profile_overrides(self.profile)

    # ------------------------------------------------------------------ polling
    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(max(0.05, self.cfg.poll_s))

    def _poll_once(self) -> None:
        result = self._probe()
        with self._lock:
            self._latest = (str(result[0] or ""), str(result[1] or ""))

    def process(self, ctx: FrameContext) -> None:
        if not self._threaded and ctx.timestamp - self._last_poll >= self.cfg.poll_s:
            self._last_poll = ctx.timestamp
            self._poll_once()
        with self._lock:
            app, title = self._latest
        if (app, title) == (self.app_name, self.window_title):
            return
        previous = self.app_name
        app_changed = app != self.app_name
        self.app_name, self.window_title = app, title
        if app_changed:
            self.emit("app_changed", app_name=app, window_title=title, previous=previous)
        self._select_profile()
        ctx.extras["app"] = {"name": app, "title": title, "profile": self.profile}

    # ------------------------------------------------------------------ profiles
    def _select_profile(self) -> None:
        wanted = match_profile(self.app_name, self.window_title, self.cfg)
        if wanted == self.profile:
            return
        previous, self.profile = self.profile, wanted
        self._restore_overrides()
        self._apply_profile_overrides(wanted)
        self.emit("app_profile_changed", profile=wanted, previous=previous, app_name=self.app_name)
        if wanted:
            self.emit("alert", text=f"Profile: {wanted}")

    def _profile(self, name: str) -> Mapping[str, Any]:
        prof = self.cfg.profiles.get(name) if name else None
        return prof if isinstance(prof, Mapping) else {}

    def _apply_profile_overrides(self, name: str) -> None:
        overrides = self._profile(name).get("overrides") or {}
        if not overrides or self.engine is None:
            return
        skipped = apply_overrides(self.engine.config, overrides, self._base)
        for path in skipped:
            logger.warning("App profile %r: unknown setting %r ignored", name, path)
        try:
            self._push_config()
        except ValueError as exc:
            logger.warning("App profile %r has invalid overrides (%s); reverting", name, str(exc).splitlines()[-1])
            self._restore_overrides()

    def _restore_overrides(self) -> None:
        if not self._base or self.engine is None:
            self._base.clear()
            return
        for path, value in self._base.items():
            *parents, leaf = path.split(".")
            target: Any = self.engine.config
            try:
                for part in parents:
                    target = getattr(target, part)
                setattr(target, leaf, value)
            except AttributeError:  # pragma: no cover - the path existed when it was captured
                continue
        self._base.clear()
        try:
            self._push_config()
        except ValueError:  # pragma: no cover - restoring known-good values
            pass

    def _push_config(self) -> None:
        assert self.engine is not None
        self._applying = True
        try:
            self.engine.apply_config(self.engine.config)
        finally:
            self._applying = False

    # ------------------------------------------------------------------ bindings
    def _wanted_events(self) -> set[str]:
        events: set[str] = set()
        for prof in self.cfg.profiles.values():
            if isinstance(prof, Mapping) and isinstance(prof.get("bindings"), Mapping):
                events.update(str(e) for e in prof["bindings"] if str(e) not in ("intent", "frame", "*"))
        return events

    def _resubscribe(self) -> None:
        if self.engine is None:
            return
        wanted = self._wanted_events()
        for name in self._subscribed_events - wanted:
            self.bus.off(name, self._on_event)
        for name in wanted - self._subscribed_events:
            self.bus.on(name, self._on_event)
        self._subscribed_events = wanted

    def _unsubscribe(self) -> None:
        if self.engine is not None:
            for name in self._subscribed_events:
                self.bus.off(name, self._on_event)
        self._subscribed_events = set()

    def _on_event(self, event: Event) -> None:
        bindings = self._profile(self.profile).get("bindings")
        if not isinstance(bindings, Mapping) or event.name not in bindings:
            return
        now = time.monotonic()
        if now - self._last_fired.get(event.name, -1e9) < BINDING_COOLDOWN_S:
            return
        try:
            intent, args = parse_binding(bindings[event.name])
        except ValueError as exc:
            logger.warning("App profile %r: bad binding for %s (%s)", self.profile, event.name, exc)
            return
        self._last_fired[event.name] = now
        self.emit(
            "intent", intent=intent, args=args, text=event.name, origin="app_profile", confidence=1.0,
            context={"app": self.app_name, "title": self.window_title, "profile": self.profile},
        )
