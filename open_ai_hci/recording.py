"""Record labelled hand landmarks and load them back for training.

Used by ``tools/record_gestures.py``; importable on its own::

    from open_ai_hci.recording import GestureRecorder, load_dataset

    with GestureRecorder("data/gestures.csv") as rec:
        rec.add("fist", hand_landmarks, handedness="Right")

    X, y, hands = load_dataset("data/gestures.csv")   # X: (n, 63) normalised features

Formats are chosen by file extension: ``.csv`` (default), ``.jsonl`` (one JSON object per
line) or ``.json`` (a single array). The *raw* normalised MediaPipe landmarks are stored, and
:func:`load_dataset` applies :func:`open_ai_hci.features.landmarks_to_features`, exactly what
the ONNX classifier does at inference time.
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .features import landmarks_to_features
from .types import HandData

__all__ = ["COLUMNS", "GestureRecorder", "load_dataset"]

COLUMNS: list[str] = ["label", "handedness", "timestamp"] + [f"{axis}{i}" for i in range(21) for axis in "xyz"]


class GestureRecorder:
    """Append-only writer for labelled hand samples.

    Args:
        path: Output file (``.csv``, ``.jsonl`` or ``.json``). Existing files are appended to.
        fmt: Force ``"csv"``, ``"jsonl"`` or ``"json"`` instead of inferring from the extension.
    """

    def __init__(self, path: str | Path, fmt: str | None = None) -> None:
        self.path = Path(path)
        self.fmt = (fmt or {".jsonl": "jsonl", ".json": "json"}.get(self.path.suffix.lower(), "csv")).lower()
        if self.fmt not in ("csv", "jsonl", "json"):
            raise ValueError("fmt must be csv, jsonl or json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.counts: Counter[str] = Counter()
        self._fh: Any = None
        self._writer: Any = None
        self._json_rows: list[dict[str, Any]] = []
        self._open()

    # ----------------------------------------------------------------------- open
    def _open(self) -> None:
        exists = self.path.is_file() and self.path.stat().st_size > 0
        if self.fmt == "csv":
            if exists:
                with self.path.open(newline="", encoding="utf-8") as fh:
                    header = next(csv.reader(fh), [])
                if header != COLUMNS:
                    raise ValueError(f"{self.path} has an incompatible header; refusing to append")
            self._fh = self.path.open("a", newline="", encoding="utf-8")
            self._writer = csv.writer(self._fh)
            if not exists:
                self._writer.writerow(COLUMNS)
        elif self.fmt == "jsonl":
            self._fh = self.path.open("a", encoding="utf-8")
        else:  # json: keep rows in memory, write the whole array on close
            if exists:
                self._json_rows = list(json.loads(self.path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------------ add
    def add(
        self,
        label: str,
        landmarks: np.ndarray | HandData,
        handedness: str | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Record one sample. ``landmarks`` is a ``(21, 3)`` array or a :class:`HandData`."""
        if isinstance(landmarks, HandData):
            handedness = handedness or landmarks.handedness
            landmarks = landmarks.landmarks
        lm = np.asarray(landmarks, dtype=np.float64).reshape(21, 3)
        ts = time.time() if timestamp is None else timestamp
        hand = handedness or "Unknown"
        if self.fmt == "csv":
            self._writer.writerow([label, hand, f"{ts:.3f}"] + [f"{v:.6f}" for v in lm.reshape(-1)])
        else:
            row = {"label": label, "handedness": hand, "timestamp": round(ts, 3), "landmarks": np.round(lm, 6).tolist()}
            if self.fmt == "jsonl":
                self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            else:
                self._json_rows.append(row)
        self.counts[label] += 1

    def __len__(self) -> int:
        return sum(self.counts.values())

    # ---------------------------------------------------------------------- close
    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        if self.fmt == "json":
            self.path.write_text(json.dumps(self._json_rows, indent=None, separators=(",", ":")), encoding="utf-8")
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> GestureRecorder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_dataset(
    path: str | Path, *, normalize: bool = True, mirror_left: bool = True
) -> tuple[np.ndarray, list[str], list[str]]:
    """Load a recording.

    Returns:
        ``(X, labels, handedness)`` where ``X`` has shape ``(n, 63)`` (float32). With
        ``normalize=True`` (default) rows are the classifier features; otherwise the raw
        flattened landmarks.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    rows: list[tuple[str, str, np.ndarray]] = []
    if suffix == ".json":
        for r in json.loads(p.read_text(encoding="utf-8")):
            rows.append((r["label"], r["handedness"], np.asarray(r["landmarks"], dtype=np.float64)))
    elif suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append((r["label"], r["handedness"], np.asarray(r["landmarks"], dtype=np.float64)))
    else:
        with p.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lm = np.array([float(r[c]) for c in COLUMNS[3:]], dtype=np.float64)
                rows.append((r["label"], r["handedness"], lm))
    if not rows:
        return np.zeros((0, 63), dtype=np.float32), [], []
    labels = [r[0] for r in rows]
    hands = [r[1] for r in rows]
    if normalize:
        x = np.stack([landmarks_to_features(r[2], r[1], mirror_left) for r in rows])
    else:
        x = np.stack([r[2].reshape(-1) for r in rows]).astype(np.float32)
    return x.astype(np.float32), labels, hands
