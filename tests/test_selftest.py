import pytest

from open_ai_hci import selftest
from open_ai_hci.__main__ import main as cli_main
from open_ai_hci._optional import is_available


def test_selftest_passes_without_hardware(capsys):
    lines = []
    results = selftest.run_selftest(out=lines.append)
    assert all(r.ok for r in results), "\n".join(lines)
    names = [r.name for r in results]
    assert {"configuration", "pipeline (synthetic hand)", "dwell click", "audit log", "plugins"} <= set(names)
    assert lines[-1].endswith("0 failed, " + lines[-1].rsplit(", ", 1)[1])


def test_selftest_websocket_check_matches_installed_extras():
    results = {r.name: r for r in selftest.run_selftest(out=lambda s: None)}
    ws = results["websocket token"]
    assert ws.skipped is (not is_available("websockets")) and ws.ok


def test_failures_are_reported_and_set_the_exit_code(monkeypatch, capsys):
    def broken():
        raise AssertionError("pinch never detected")

    monkeypatch.setattr(selftest, "check_pipeline", broken)
    assert selftest.main([]) == 1
    out = capsys.readouterr().out
    assert "[!!] pipeline (synthetic hand)" in out and "pinch never detected" in out and "1 failed" in out


def test_cli_subcommand(capsys):
    assert cli_main(["selftest"]) == 0
    assert "selftest (no hardware needed)" in capsys.readouterr().out


def test_hardware_checks_report_a_missing_camera_clearly(capsys):
    results = selftest.run_selftest(hardware=True, camera="/nonexistent/video.mp4", out=lambda s: None)
    by = {r.name: r for r in results}
    assert not by["camera"].ok and "could not open camera" in by["camera"].detail
    assert not by["real tracking"].ok
    assert by["configuration"].ok  # software checks still ran and passed


@pytest.mark.skipif(not is_available("cv2"), reason="OpenCV missing")
def test_camera_check_reads_a_frame_from_a_video_file(tmp_path):
    import cv2
    import numpy as np

    path = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(3):
        vw.write(np.zeros((240, 320, 3), np.uint8))
    vw.release()
    assert "320x240 frame received" in selftest.check_camera(path)
