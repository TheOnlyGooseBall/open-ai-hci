"""Dwell click: hold the cursor still and it clicks (accessibility, v0.4).

For people who cannot pinch (tremor, limited finger control, one-handed use), or for hands-busy situations. Turn it on
with ``DwellConfig`` (``dwell.enabled: true``)::

    cfg = HCIConfig(); cfg.dwell.enabled = True; cfg.dwell.dwell_s = 1.2

Events (all carry the screen position)::

    dwell_progress   fraction 0..1 while the cursor holds still (drive a progress ring in your UI)
    dwell_cancel     the cursor moved away, or control paused / the hand was lost, before the click
    dwell_click      the click: x, y, button ("left" | "right" | "double")

:class:`~open_ai_hci.actions.os_mouse.OSMouseAction` turns ``dwell_click`` into a real click. After a click the cursor
must leave the radius before the next one can start, so resting your hand never machine-guns clicks.
"""
from __future__ import annotations

import math

from ..config import DwellConfig
from ..types import FrameContext
from .base import BaseProcessor

__all__ = ["DwellClickProcessor"]


class DwellClickProcessor(BaseProcessor):
    """Emits ``dwell_click`` when the smoothed cursor stays inside ``radius_px`` for ``dwell_s`` seconds."""

    name = "dwell"

    def __init__(self, config: DwellConfig | None = None) -> None:
        self._cfg = config
        self._anchor: tuple[float, float] | None = None
        self._since = 0.0
        self._fired = False  # clicked at this anchor already: wait until the cursor leaves
        self._active = False  # a dwell_progress run is in flight

    @property
    def cfg(self) -> DwellConfig:
        return self._cfg if self._cfg is not None else self.config.dwell

    def reset(self) -> None:
        self._cancel()
        self._anchor = None
        self._fired = False

    def reconfigure(self) -> None:
        self.reset()

    def _cancel(self) -> None:
        if self._active:
            self._active = False
            self.emit("dwell_cancel")

    def process(self, ctx: FrameContext) -> None:
        if not self.cfg.enabled:  # always present in the default pipeline so the GUI can switch it on live
            if self._anchor is not None or self._active:
                self.reset()
            return
        cur = ctx.cursor
        blocked = (
            cur is None
            or not cur.active
            or ctx.paused
            or ctx.pinch_status in ("HOLDING CLICK", "RIGHT CLICK", "ZOOM", "PAUSED")
        )
        if blocked:  # pinching / paused / hand lost: dwell must neither click nor keep its anchor
            self.reset()
            return
        assert cur is not None
        radius = self.cfg.radius_px
        if self._anchor is None or math.hypot(cur.x - self._anchor[0], cur.y - self._anchor[1]) > radius:
            self._cancel()
            self._anchor = (cur.x, cur.y)
            self._since = ctx.timestamp
            self._fired = False
            return
        if self._fired:
            return
        held = ctx.timestamp - self._since
        if held >= self.cfg.dwell_s:
            self._fired = True
            self._active = False
            self.emit("dwell_click", x=self._anchor[0], y=self._anchor[1], button=self.cfg.button)
        else:
            self._active = True
            self.emit("dwell_progress", progress=min(1.0, held / self.cfg.dwell_s), x=cur.x, y=cur.y)
