"""Append-only JSON-lines audit log of what the framework did (v0.4).

Answers "what just clicked / typed / got sent to my computer?" after the fact. One JSON object per line::

    {"ts": "2026-12-06T15:41:02.113+05:00", "event": "intent", "source": "llm_router",
     "data": {"intent": "hotkey", "args": {"keys": "ctrl+s"}, "origin": "llm"}}

Cursor movement, raw frames and landmarks are never written. Enable with ``AuditConfig`` (``audit.enabled: true``) or
add ``AuditLog("path.jsonl")`` to an engine yourself. Security-relevant WebSocket bridge events
(``ws_client_connected``, ``ws_client_disconnected``, ``ws_auth_failed``, ``ws_origin_rejected``) are recorded too.
The log is plain text on your disk: it can contain what you dictated or typed through voice / LLM intents.
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..event_bus import Event, EventCallback
from ..types import jsonable
from .base import BaseAction

__all__ = ["AuditLog", "DEFAULT_AUDIT_EVENTS"]

logger = logging.getLogger("open_ai_hci")

#: Events that change something on the computer or about how it is controlled.
DEFAULT_AUDIT_EVENTS: tuple[str, ...] = (
    "engine_start", "engine_stop",
    "pinch_start", "pinch_end", "right_click", "dwell_click", "zoom_start",
    "intent", "voice_command", "alert", "llm_error", "error",
    "control_paused", "control_resumed", "app_profile_changed",
)

_MAX_FIELD_CHARS = 500  # keep one runaway LLM answer from bloating the log


class AuditLog(BaseAction):
    """Writes selected events to a JSON-lines file. Thread-safe; rotates to ``<path>.1`` past ``max_mb``.

    Args:
        path: Log file (created with its parent folders; appended to across runs).
        events: Event names to record (default :data:`DEFAULT_AUDIT_EVENTS`). Gesture events bound to hotkeys in the
            keyboard action are added automatically.
        max_mb: Rotate when the file exceeds this size (``0`` = never).
    """

    name = "audit_log"

    def __init__(self, path: str | Path = "open-ai-hci-audit.jsonl", *, events: Iterable[str] | None = None, max_mb: float = 5.0) -> None:
        super().__init__()
        self.path = Path(path)
        self.events = list(events) if events else list(DEFAULT_AUDIT_EVENTS)
        self.max_mb = max_mb
        self._lock = threading.Lock()
        self._fh: Any = None

    # ------------------------------------------------------------------ lifecycle
    def setup(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._fh = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - held open for the engine's lifetime
        super().setup()

    def close(self) -> None:
        super().close()
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def subscriptions(self) -> dict[str, EventCallback]:
        names = list(self.events)
        if self.engine is not None:
            from .os_keyboard import OSKeyboardAction

            kb = self.engine.get(OSKeyboardAction)
            if kb is not None:
                names.extend(n for n in kb.bindings if n not in names)
        return {n: self._on_event for n in dict.fromkeys(names)}

    # ------------------------------------------------------------------ writing
    def _on_event(self, event: Event) -> None:
        self.record(event.name, source=event.source, **{k: v for k, v in event.data.items() if k != "ctx"})

    def record(self, event: str, *, source: str = "", **data: Any) -> None:
        """Write one entry. Safe to call from any thread; silently ignored when the log is not open."""
        entry = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "event": event,
            "source": source,
            "data": _clip(jsonable(data)),
        }
        line = json.dumps(entry, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            if self._fh is None:
                return
            try:
                self._fh.write(line + "\n")
                self._fh.flush()
                self._rotate_if_needed()
            except OSError:
                logger.warning("Could not write to the audit log %s", self.path, exc_info=True)

    def _rotate_if_needed(self) -> None:
        if not self.max_mb or self._fh.tell() < self.max_mb * 1024 * 1024:
            return
        self._fh.close()
        backup = self.path.with_name(self.path.name + ".1")
        backup.unlink(missing_ok=True)
        self.path.replace(backup)
        self._fh = open(self.path, "a", encoding="utf-8")  # noqa: SIM115


def _clip(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= _MAX_FIELD_CHARS else value[:_MAX_FIELD_CHARS] + "…"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value[:50]]
    return value
