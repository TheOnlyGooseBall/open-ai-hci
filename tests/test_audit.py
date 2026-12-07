import json
import threading

from open_ai_hci import AuditConfig, HCIConfig, HCIEngine, OSKeyboardAction
from open_ai_hci.actions.audit_log import AuditLog


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_records_actions_but_never_cursor_movement(bare_engine, tmp_path):
    path = tmp_path / "logs" / "audit.jsonl"  # parent folder is created
    bare_engine.add_action(AuditLog(path))
    bare_engine.setup()
    bare_engine.emit("cursor_move", x=1, y=2)
    bare_engine.emit("right_click", x=5, y=6)
    bare_engine.emit("intent", intent="hotkey", args={"keys": "ctrl+s"}, origin="llm")
    bare_engine.emit("frame_noise_not_subscribed", a=1)
    bare_engine.close()
    rows = read(path)
    assert [r["event"] for r in rows] == ["right_click", "intent"]
    assert rows[1]["data"]["args"] == {"keys": "ctrl+s"} and rows[1]["data"]["origin"] == "llm"
    assert rows[0]["ts"].count(":") >= 2 and "T" in rows[0]["ts"]


def test_appends_across_runs_and_clips_huge_fields(tmp_path):
    path = tmp_path / "a.jsonl"
    for _ in range(2):
        e = HCIEngine(sensors=[], processors=[], actions=[AuditLog(path)])
        with e:
            e.emit("voice_command", text="x" * 5000)
    rows = read(path)
    assert len(rows) == 2 and len(rows[0]["data"]["text"]) <= 501


def test_keyboard_bindings_are_audited_automatically(bare_engine, fake_pag, tmp_path):
    bare_engine.add_action(OSKeyboardAction({"gesture_peace": "alt+left"}, pyautogui_module=fake_pag))
    bare_engine.add_action(AuditLog(tmp_path / "a.jsonl"))
    bare_engine.setup()
    bare_engine.emit("gesture_peace")
    bare_engine.close()
    events = [r["event"] for r in read(tmp_path / "a.jsonl")]
    assert "gesture_peace" in events  # bound gesture audited; the keyboard's own "alert" is logged too


def test_custom_event_list(bare_engine, tmp_path):
    bare_engine.add_action(AuditLog(tmp_path / "a.jsonl", events=["blink"]))
    bare_engine.setup()
    bare_engine.emit("blink", ear=0.1)
    bare_engine.emit("right_click", x=0, y=0)
    bare_engine.close()
    assert [r["event"] for r in read(tmp_path / "a.jsonl")] == ["blink"]


def test_rotation(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path, max_mb=0.001)  # ~1 KB
    e = HCIEngine(sensors=[], processors=[], actions=[log])
    with e:
        for i in range(60):
            log.record("alert", text="y" * 50, n=i)
    assert (tmp_path / "a.jsonl.1").exists() and path.exists()
    assert path.stat().st_size < 2000


def test_record_is_thread_safe_and_inert_when_closed(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    log.record("alert", text="before open")  # ignored: not open yet
    e = HCIEngine(sensors=[], processors=[], actions=[log])
    with e:
        threads = [threading.Thread(target=lambda: [log.record("alert", n=j) for j in range(50)]) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    log.record("alert", text="after close")
    assert len(read(path)) == 400  # every line intact JSON, none lost or torn


def test_enabled_by_config_in_default_pipeline(tmp_path):
    cfg = HCIConfig(audit=AuditConfig(enabled=True, path=str(tmp_path / "x.jsonl")))
    assert any(isinstance(a, AuditLog) for a in HCIEngine(cfg).actions)
    assert not any(isinstance(a, AuditLog) for a in HCIEngine(HCIConfig()).actions)
