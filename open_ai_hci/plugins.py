"""Third-party plugins discovered through Python entry points (v0.4).

A plugin is an ordinary pip package that registers a sensor, processor or action class under one of three
entry-point groups. Nothing is loaded automatically: you opt in by name (``plugins.load`` in the config, the
``--plugin`` command-line flag, or :meth:`HCIEngine.add_plugin`), so installing a package can never silently
start controlling your computer.

In the plugin's ``pyproject.toml``::

    [project.entry-points."open_ai_hci.actions"]
    beep = "my_package.beep:BeepAction"

    [project.entry-points."open_ai_hci.processors"]
    my_gesture = "my_package.gestures:MyGestureProcessor"

    [project.entry-points."open_ai_hci.sensors"]
    depth = "my_package.depth:DepthSensor"

Use it::

    open-ai-hci plugins                 # list what is installed
    open-ai-hci --plugin beep           # run with it
    # or in config.yaml:  plugins: {load: [beep], options: {beep: {volume: 0.5}}}
    # or in code:         engine.add_plugin("beep", volume=0.5)

The class is instantiated with the ``options`` mapping as keyword arguments, so it needs a no-argument-friendly
constructor (all parameters optional).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from typing import TYPE_CHECKING, Any

from ._component import Component
from .actions.base import BaseAction
from .processors.base import BaseProcessor
from .sensors.base import BaseSensor

if TYPE_CHECKING:  # pragma: no cover
    from .engine import HCIEngine

__all__ = ["GROUPS", "PluginInfo", "PluginError", "discover", "find", "load_plugin"]

logger = logging.getLogger("open_ai_hci")

#: entry-point group -> (layer name, required base class)
GROUPS: dict[str, tuple[str, type[Component]]] = {
    "open_ai_hci.sensors": ("sensor", BaseSensor),
    "open_ai_hci.processors": ("processor", BaseProcessor),
    "open_ai_hci.actions": ("action", BaseAction),
}


class PluginError(RuntimeError):
    """A plugin is missing, broken, or not a valid sensor / processor / action."""


@dataclass(frozen=True)
class PluginInfo:
    """One registered entry point (not imported yet)."""

    name: str
    layer: str  # "sensor" | "processor" | "action"
    target: str  # "package.module:Class"
    distribution: str  # the pip package that provides it ("" if unknown)
    entry_point: Any = None  # importlib.metadata.EntryPoint

    def load_class(self) -> type[Component]:
        """Import the plugin class and check that it is the right kind of component."""
        try:
            cls = self.entry_point.load()
        except Exception as exc:  # a broken third-party package must not crash the host app
            raise PluginError(f"Plugin {self.name!r} ({self.target}) could not be imported: {type(exc).__name__}: {exc}") from exc
        base = next(b for _g, (layer, b) in GROUPS.items() if layer == self.layer)
        if not (isinstance(cls, type) and issubclass(cls, base)):
            raise PluginError(f"Plugin {self.name!r} ({self.target}) must be a subclass of {base.__name__}")
        return cls


def _entry_points(group: str) -> list[Any]:
    try:
        return list(metadata.entry_points(group=group))
    except TypeError:  # pragma: no cover - Python < 3.10 API (not supported, kept harmless)
        return list(metadata.entry_points().get(group, []))


def discover() -> list[PluginInfo]:
    """List every installed plugin without importing any of them. Sorted by layer then name."""
    found: list[PluginInfo] = []
    for group, (layer, _base) in GROUPS.items():
        for ep in _entry_points(group):
            dist = getattr(getattr(ep, "dist", None), "name", "") or ""
            found.append(PluginInfo(ep.name, layer, ep.value, dist, ep))
    return sorted(found, key=lambda p: (p.layer, p.name))


def find(name: str, *, layer: str | None = None) -> PluginInfo:
    """Look up one plugin by name (and optionally layer). Raises :class:`PluginError` if absent or ambiguous."""
    matches = [p for p in discover() if p.name == name and (layer is None or p.layer == layer)]
    if not matches:
        installed = ", ".join(sorted({p.name for p in discover()})) or "none installed"
        raise PluginError(f"No plugin named {name!r} (installed: {installed}). Install its package with pip first.")
    if len(matches) > 1:
        kinds = ", ".join(f"{p.layer} from {p.distribution or '?'}" for p in matches)
        raise PluginError(f"Plugin name {name!r} is ambiguous ({kinds}); pass layer=... to choose.")
    return matches[0]


def load_plugin(name: str, options: dict[str, Any] | None = None, *, layer: str | None = None) -> Component:
    """Import and instantiate a plugin by name. The caller adds it to an engine (see :meth:`HCIEngine.add_plugin`)."""
    info = find(name, layer=layer)
    cls = info.load_class()
    try:
        return cls(**(options or {}))
    except TypeError as exc:
        raise PluginError(f"Plugin {name!r} rejected its options {sorted(options or {})}: {exc}") from exc


def add_to_engine(engine: HCIEngine, name: str, options: dict[str, Any] | None = None) -> Component:
    """Load a plugin and add it to the right layer of ``engine``."""
    info = find(name)
    component = load_plugin(name, options, layer=info.layer)
    adder: Callable[[Any], Any] = {
        "sensor": engine.add_sensor,
        "processor": engine.add_processor,
        "action": engine.add_action,
    }[info.layer]
    adder(component)
    return component
