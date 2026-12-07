from types import SimpleNamespace

import pytest

from open_ai_hci import BaseAction, BaseProcessor, BaseSensor, HCIConfig, HCIEngine
from open_ai_hci import plugins as plugins_mod
from open_ai_hci.__main__ import main as cli_main
from open_ai_hci.plugins import PluginError


class BeepAction(BaseAction):
    name = "beep"

    def __init__(self, volume: float = 1.0) -> None:
        super().__init__()
        self.volume = volume
        self.beeps = 0

    def subscriptions(self):
        return {"pinch_start": lambda e: setattr(self, "beeps", self.beeps + 1)}


class CountProcessor(BaseProcessor):
    name = "counter"

    def process(self, ctx):
        pass


class DepthSensor(BaseSensor):
    name = "depth"

    def process(self, ctx):
        pass


class NotAComponent:
    pass


def fake_ep(name, cls, dist="demo-pkg"):
    return SimpleNamespace(name=name, value=f"demo:{cls.__name__}", load=lambda: cls, dist=SimpleNamespace(name=dist))


@pytest.fixture
def installed(monkeypatch):
    table = {
        "open_ai_hci.sensors": [fake_ep("depth", DepthSensor)],
        "open_ai_hci.processors": [fake_ep("counter", CountProcessor), fake_ep("junk", NotAComponent)],
        "open_ai_hci.actions": [fake_ep("beep", BeepAction)],
    }
    monkeypatch.setattr(plugins_mod, "_entry_points", lambda group: table.get(group, []))
    return table


def test_discover_lists_without_importing(installed):
    found = plugins_mod.discover()
    assert [(p.layer, p.name) for p in found] == [
        ("action", "beep"), ("processor", "counter"), ("processor", "junk"), ("sensor", "depth"),
    ]
    assert found[0].distribution == "demo-pkg" and found[0].target == "demo:BeepAction"


def test_add_plugin_puts_each_kind_in_its_layer_with_options(installed):
    engine = HCIEngine(sensors=[], processors=[], actions=[])
    beep = engine.add_plugin("beep", volume=0.25)
    engine.add_plugin("counter")
    engine.add_plugin("depth")
    assert isinstance(beep, BeepAction) and beep.volume == 0.25 and beep in engine.actions
    assert [p.name for p in engine.processors] == ["counter"] and [s.name for s in engine.sensors] == ["depth"]
    engine.setup()
    engine.emit("pinch_start", x=0, y=0, distance=1.0, handedness="Right")
    assert beep.beeps == 1  # the plugin action really is wired to the bus
    engine.close()


def test_config_load_extends_the_default_pipeline(installed):
    cfg = HCIConfig()
    cfg.plugins.load = ["beep"]
    cfg.plugins.options = {"beep": {"volume": 0.5}}
    engine = HCIEngine(cfg)
    beep = engine.get(BeepAction)
    assert beep is not None and beep.volume == 0.5
    assert [a.name for a in engine.actions] == ["os_mouse", "beep"]


def test_config_plugins_do_not_touch_an_explicit_pipeline(installed):
    cfg = HCIConfig()
    cfg.plugins.load = ["beep"]
    assert HCIEngine(cfg, sensors=[], processors=[], actions=[]).actions == []


def test_errors_are_specific(installed):
    with pytest.raises(PluginError, match="No plugin named 'nope'.*installed: beep"):
        plugins_mod.find("nope")
    with pytest.raises(PluginError, match="must be a subclass of BaseProcessor"):
        plugins_mod.load_plugin("junk")
    with pytest.raises(PluginError, match="rejected its options"):
        plugins_mod.load_plugin("beep", {"loudness": 11})


def test_ambiguous_names_need_a_layer(monkeypatch):
    table = {"open_ai_hci.sensors": [fake_ep("twin", DepthSensor, "a")], "open_ai_hci.actions": [fake_ep("twin", BeepAction, "b")]}
    monkeypatch.setattr(plugins_mod, "_entry_points", lambda group: table.get(group, []))
    with pytest.raises(PluginError, match="ambiguous"):
        plugins_mod.find("twin")
    assert plugins_mod.find("twin", layer="action").distribution == "b"


def test_broken_import_is_reported_not_raised_raw(monkeypatch):
    def boom():
        raise ImportError("missing dependency")

    ep = SimpleNamespace(name="bad", value="x:Y", load=boom, dist=None)
    monkeypatch.setattr(plugins_mod, "_entry_points", lambda g: [ep] if g == "open_ai_hci.actions" else [])
    with pytest.raises(PluginError, match="could not be imported: ImportError: missing dependency"):
        plugins_mod.load_plugin("bad")


def test_cli_lists_plugins(installed, capsys):
    assert cli_main(["plugins"]) == 0
    out = capsys.readouterr().out
    assert "beep" in out and "demo-pkg" in out and "4 plugin(s)" in out


def test_cli_plugins_when_none_installed(monkeypatch, capsys):
    monkeypatch.setattr(plugins_mod, "_entry_points", lambda g: [])
    assert cli_main(["plugins"]) == 0
    assert "No open-ai-hci plugins installed" in capsys.readouterr().out


def test_config_validation_of_plugins_section():
    cfg = HCIConfig()
    cfg.plugins.options = {"beep": "loud"}  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="plugins.options"):
        cfg.validate()
