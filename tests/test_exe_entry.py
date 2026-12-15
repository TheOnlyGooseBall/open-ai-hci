import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("exe_entry", Path(__file__).resolve().parent.parent / "tools" / "exe_entry.py")
exe_entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exe_entry)


def run(argv):
    calls = []
    code = exe_entry.dispatch(
        argv,
        cli=lambda a: calls.append(("cli", a)) or 11,
        gui=lambda a: calls.append(("gui", a)) or 22,
        hide_console=lambda: calls.append(("hide", None)),
    )
    return code, calls


def test_double_click_opens_the_gui_and_hides_the_console():
    assert run([]) == (22, [("hide", None), ("gui", [])])


def test_arguments_go_to_the_command_line():
    assert run(["doctor"]) == (11, [("cli", ["doctor"])])
    assert run(["--version"]) == (11, [("cli", ["--version"])])
    assert run(["gui", "--config", "x.yaml"]) == (11, [("cli", ["gui", "--config", "x.yaml"])])


def test_the_gui_relaunch_for_record_and_train_works_without_dash_m():
    assert run(["-m", "open_ai_hci", "record", "--label", "a"]) == (11, [("cli", ["record", "--label", "a"])])
    assert run(["-m", "open_ai_hci", "train", "--data", "d.csv"]) == (11, [("cli", ["train", "--data", "d.csv"])])


def test_hiding_the_console_is_a_noop_off_windows(monkeypatch):
    monkeypatch.setattr(exe_entry.sys, "platform", "linux")
    exe_entry._hide_own_console()  # must not raise or touch ctypes.windll
