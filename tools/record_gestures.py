#!/usr/bin/env python3
"""Record labelled hand landmarks from the webcam (or a video) to CSV / JSONL / JSON for AI training.

Interactive (default)::

    python tools/record_gestures.py --labels fist,open,point,peace --out data/gestures.csv

    keys:  1-9  choose the label        SPACE  start / stop recording
           q    quit and save           (a countdown runs before recording starts)

Hands-free (e.g. from a video file of one gesture)::

    python tools/record_gestures.py --label fist --source fist.mp4 --auto --out data/gestures.csv

Tips for a good dataset: record each label from several distances and angles, with both hands,
in different lighting, and add a ``none`` class with relaxed / in-between hand poses so the
classifier learns what *not* to fire on. Then train any classifier on
``open_ai_hci.recording.load_dataset`` features and export to ONNX (see the README).
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import cv2

from open_ai_hci import HandConfig, HandSensor, HCIConfig, HCIEngine
from open_ai_hci.recording import GestureRecorder
from open_ai_hci.ui.hud import HUD


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--label", help="single label for this session")
    g.add_argument("--labels", help="comma-separated labels; switch with keys 1-9")
    p.add_argument("--out", default="data/gestures.csv", help="output file (.csv, .jsonl or .json); appended to if it exists")
    p.add_argument("--source", default="0", help="camera index or video file (default 0)")
    p.add_argument("--samples", type=int, default=300, help="target samples per label (progress shown; --auto stops there)")
    p.add_argument("--countdown", type=float, default=3.0, help="seconds between SPACE and recording start")
    p.add_argument("--hand", choices=["Left", "Right", "any"], default="any", help="only record this hand")
    p.add_argument("--auto", action="store_true", help="record immediately, no window, stop after --samples (or end of video)")
    p.add_argument("--min-score", type=float, default=0.8, help="skip samples with lower handedness confidence")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    labels = [args.label] if args.label else [s.strip() for s in args.labels.split(",") if s.strip()]
    if not labels or len(labels) > 9:
        print("Provide between 1 and 9 labels.", file=sys.stderr)
        return 2

    cfg = HCIConfig()
    cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
    cfg.camera.frame_skip = 1
    cfg.hand = HandConfig(max_hands=1, detection_confidence=0.7, tracking_confidence=0.7)
    engine = HCIEngine(cfg, sensors=[HandSensor()], processors=[], actions=[])
    hud = HUD(cfg.hud)
    hud.attach(engine)
    hud.cfg.show_skeleton = True
    hud.cfg.show_landmarks = False
    hud.cfg.title = "Gesture recorder"

    recorder = GestureRecorder(args.out)
    current = 0
    recording = args.auto
    record_from = 0.0
    window = "open-ai-hci gesture recorder"

    engine.setup()
    cap = engine._open_camera()
    print(f"Recording to {Path(args.out).resolve()}  | labels: {', '.join(labels)}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            engine.frame_index += 1
            ctx = engine._process(frame)
            label = labels[current]
            hand = ctx.hand
            usable = hand is not None and hand.score >= args.min_score and (args.hand == "any" or hand.handedness == args.hand)

            if recording and time.monotonic() >= record_from and usable and recorder.counts[label] < args.samples:
                recorder.add(label, hand)

            if args.auto:
                if recorder.counts[label] >= args.samples:
                    break
                continue

            hud.draw(ctx)
            _overlay(ctx.frame, labels, current, recorder, args.samples, recording, record_from, usable)
            cv2.imshow(window, ctx.frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = not recording
                if recording:
                    record_from = time.monotonic() + args.countdown
                recorder.flush()
            elif ord("1") <= key <= ord("9") and key - ord("1") < len(labels):
                current = key - ord("1")
                recording = False
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recorder.close()
        engine.close()
    summary = ", ".join(f"{k}: {v}" for k, v in recorder.counts.items()) or "nothing recorded"
    print(f"Saved {len(recorder)} samples to {args.out} ({summary})")
    return 0


def _overlay(frame, labels, current, recorder, target, recording, record_from, usable) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 34 - 22 * len(labels)), (360, h), (0, 0, 0), -1)
    y = h - 14 - 22 * len(labels)
    state = "REC" if recording and time.monotonic() >= record_from else ("GET READY" if recording else "paused")
    color = (0, 0, 255) if state == "REC" else (0, 200, 255) if state == "GET READY" else (200, 200, 200)
    cv2.putText(frame, f"{state}  hand: {'ok' if usable else 'not usable'}   [SPACE] toggle  [q] quit", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for i, name in enumerate(labels):
        marker = ">" if i == current else " "
        txt = f"{marker}[{i + 1}] {name}: {recorder.counts[name]}/{target}"
        cv2.putText(frame, txt, (10, y + 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if i == current else (255, 255, 255), 1)


if __name__ == "__main__":
    sys.exit(main())
