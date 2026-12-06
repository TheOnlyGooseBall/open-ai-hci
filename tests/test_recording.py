import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import hand_landmarks, make_hand

from open_ai_hci.features import landmarks_to_features
from open_ai_hci.recording import COLUMNS, GestureRecorder, load_dataset

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["g.csv", "g.jsonl", "g.json"])
def test_round_trip_in_every_format(tmp_path, name):
    path = tmp_path / name
    lm_a, lm_b = hand_landmarks((600, 300), (560, 340)), hand_landmarks((700, 200), (690, 260))
    with GestureRecorder(path) as rec:
        rec.add("fist", lm_a, "Right")
        rec.add("open", make_hand((700, 200), (690, 260), handedness="Left"))
        assert len(rec) == 2 and rec.counts == {"fist": 1, "open": 1}
    X, y, hands = load_dataset(path)
    assert y == ["fist", "open"] and hands == ["Right", "Left"]
    assert X.shape == (2, 63) and X.dtype == np.float32
    assert X[0] == pytest.approx(landmarks_to_features(lm_a, "Right"), abs=1e-5)
    assert X[1] == pytest.approx(landmarks_to_features(lm_b, "Left"), abs=1e-5)  # same features the classifier sees
    raw, _, _ = load_dataset(path, normalize=False)
    assert raw[0] == pytest.approx(lm_a.reshape(-1), abs=1e-5)


@pytest.mark.parametrize("name", ["g.csv", "g.jsonl", "g.json"])
def test_appends_to_existing_files(tmp_path, name):
    path = tmp_path / name
    for label in ("a", "b"):
        with GestureRecorder(path) as rec:
            rec.add(label, hand_landmarks((1, 1), (2, 2)))
    assert load_dataset(path)[1] == ["a", "b"]


def test_csv_layout_and_header_guard(tmp_path):
    path = tmp_path / "g.csv"
    with GestureRecorder(path) as rec:
        rec.add("x", hand_landmarks((10, 10), (20, 20)))
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == COLUMNS and len(lines) == 2 and len(COLUMNS) == 66
    path.write_text("wrong,header\n1,2\n")
    with pytest.raises(ValueError, match="incompatible"):
        GestureRecorder(path)


def test_invalid_format_and_empty_dataset(tmp_path):
    with pytest.raises(ValueError):
        GestureRecorder(tmp_path / "x.csv", fmt="xml")
    GestureRecorder(tmp_path / "empty.csv").close()
    X, y, h = load_dataset(tmp_path / "empty.csv")
    assert X.shape == (0, 63) and y == [] and h == []


def test_jsonl_is_one_object_per_line(tmp_path):
    path = tmp_path / "g.jsonl"
    with GestureRecorder(path) as rec:
        rec.add("x", hand_landmarks((10, 10), (20, 20)))
        rec.add("y", hand_landmarks((10, 10), (20, 20)))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["label"] for r in rows] == ["x", "y"] and len(rows[0]["landmarks"]) == 21


def test_cli_records_from_a_video_without_a_window(tmp_path, monkeypatch):
    """End-to-end: tools/record_gestures.py --auto on a synthetic video, with a fake hand detector."""
    import cv2

    video = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(12):
        vw.write(np.zeros((240, 320, 3), np.uint8))
    vw.release()

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import record_gestures
    finally:
        sys.path.pop(0)

    from conftest import FakeHandBackend

    import open_ai_hci.sensors.hand_sensor as hs

    monkeypatch.setattr(hs, "create_hand_backend", lambda cfg, mp_cfg: FakeHandBackend([((100, 100), (120, 130))] * 50))
    out = tmp_path / "out.csv"
    code = record_gestures.main(["--label", "pinch", "--source", str(video), "--auto", "--samples", "5", "--out", str(out)])
    assert code == 0
    X, y, _ = load_dataset(out)
    assert y == ["pinch"] * 5 and X.shape == (5, 63)
