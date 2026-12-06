"""Shared drawing for everything the camera sees: hands (left / right), body pose, objects, cursor target.

Used by the OpenCV :class:`~open_ai_hci.ui.hud.HUD` and by the desktop GUI's **Live Camera View**, so both show
exactly the same picture. Every layer can be switched on or off with :class:`OverlayOptions`.

Colours (BGR): left hand blue, right hand green, body skeleton pink, objects yellow.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..types import HAND_CONNECTIONS, POSE_CONNECTIONS, FrameContext, HandData, HandLandmark

__all__ = [
    "OverlayOptions",
    "LEFT_COLOR",
    "RIGHT_COLOR",
    "POSE_COLOR",
    "OBJECT_COLOR",
    "hand_color",
    "draw_hands",
    "draw_pose",
    "draw_objects",
    "draw_cursor_target",
    "draw_overlay",
    "render_live_frame",
    "encode_png",
]

LEFT_COLOR = (255, 150, 50)  # blue
RIGHT_COLOR = (90, 220, 90)  # green
OTHER_COLOR = (200, 200, 200)  # handedness unknown
POSE_COLOR = (220, 120, 255)  # pink
OBJECT_COLOR = (0, 220, 255)  # yellow
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_VISIBILITY = 0.4


@dataclass
class OverlayOptions:
    """Which layers to draw."""

    left_hand: bool = True
    right_hand: bool = True
    pose: bool = True
    objects: bool = True
    cursor: bool = True  # fingertip target + pinch status
    labels: bool = True  # "LEFT" / "RIGHT" next to the wrist

    def with_(self, **changes: bool) -> OverlayOptions:
        return replace(self, **changes)


def hand_color(handedness: str) -> tuple[int, int, int]:
    return {"Left": LEFT_COLOR, "Right": RIGHT_COLOR}.get(handedness, OTHER_COLOR)


def _label(frame: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float | None = None) -> None:
    """Text with a dark outline so it reads on any background; kept inside the frame.

    The size follows the frame width (0.5 at 640 px, 0.9 at 1280 px), so the text stays readable after a shrink.
    """
    h, w = frame.shape[:2]
    scale = scale if scale is not None else max(0.5, 0.9 * w / 1280)
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = int(min(max(2, org[0]), max(2, w - tw - 2)))
    y = int(min(max(th + 2, org[1]), h - 3))
    thick = 2 if scale > 0.7 else 1
    cv2.putText(frame, text, (x, y), FONT, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw_hands(frame: np.ndarray, hands: list[HandData], *, left: bool = True, right: bool = True, labels: bool = True) -> None:
    """21 joints + bones per hand, colour-coded by side, with a ``LEFT`` / ``RIGHT`` label at the wrist."""
    for hand in hands:
        side = hand.handedness
        if (side == "Left" and not left) or (side == "Right" and not right):
            continue
        color = hand_color(side)
        pts = [hand.px(i) for i in range(21)]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 4, WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, p, 3, color, -1, cv2.LINE_AA)
        if labels:
            wx, wy = pts[HandLandmark.WRIST]
            _label(frame, side.upper() if side in ("Left", "Right") else "HAND", (wx - 20, wy + 24), color)


def draw_pose(frame: np.ndarray, poses: list, *, color: tuple[int, int, int] = POSE_COLOR) -> None:
    """All 33 body joints (when visible) and the bones between them."""
    for pose in poses:
        n = len(pose.landmarks)
        pts = [pose.px(i) for i in range(n)]
        vis = pose.visibility
        for a, b in POSE_CONNECTIONS:
            if a < n and b < n and vis[a] > MIN_VISIBILITY and vis[b] > MIN_VISIBILITY:
                cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if vis[i] > MIN_VISIBILITY:
                cv2.circle(frame, p, 4, WHITE, -1, cv2.LINE_AA)
                cv2.circle(frame, p, 3, color, -1, cv2.LINE_AA)


def draw_objects(frame: np.ndarray, objects: list, *, color: tuple[int, int, int] = OBJECT_COLOR) -> None:
    """A box per detected object with ``label NN%`` above it."""
    for obj in objects:
        x, y, w, h = (int(v) for v in obj.bbox)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        _label(frame, f"{obj.label} {obj.score:.0%}", (x + 2, y - 6 if y > 18 else y + 16), color)


def draw_cursor_target(frame: np.ndarray, ctx: FrameContext) -> None:
    """Crosshair on the cursor hand's index fingertip, ringed in the pinch-status colour, with the status text."""
    if not ctx.hands:
        return
    from .hud import pinch_color  # local: hud imports this module

    hand = ctx.hands[0]
    x, y = hand.index_tip
    color = pinch_color(ctx.pinch_status)
    cv2.circle(frame, (x, y), 16, color, 2, cv2.LINE_AA)
    cv2.line(frame, (x - 24, y), (x - 8, y), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x + 8, y), (x + 24, y), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x, y - 24), (x, y - 8), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x, y + 8), (x, y + 24), color, 2, cv2.LINE_AA)
    if ctx.pinch_status and ctx.pinch_status != "NO HAND DETECTED":
        _label(frame, ctx.pinch_status, (x + 22, y - 22), color)


def draw_overlay(frame: np.ndarray, ctx: FrameContext, options: OverlayOptions | None = None) -> np.ndarray:
    """Draw every enabled layer onto ``frame`` (in place) and return it. Objects first, so hands stay on top."""
    opt = options or OverlayOptions()
    if opt.objects and ctx.objects:
        draw_objects(frame, ctx.objects)
    if opt.pose and ctx.poses:
        draw_pose(frame, ctx.poses)
    if (opt.left_hand or opt.right_hand) and ctx.hands:
        draw_hands(frame, ctx.hands, left=opt.left_hand, right=opt.right_hand, labels=opt.labels)
    if opt.cursor and (opt.left_hand or opt.right_hand):
        draw_cursor_target(frame, ctx)
    return frame


def render_live_frame(ctx: FrameContext, options: OverlayOptions | None = None, max_width: int = 640) -> np.ndarray:
    """A BGR copy of the camera frame with the overlays, downscaled to at most ``max_width`` pixels wide.

    Drawing happens at full resolution (so the lines stay crisp), the shrink afterwards. ``ctx.frame`` is not modified.
    """
    img = draw_overlay(ctx.frame.copy(), ctx, options)
    h, w = img.shape[:2]
    if max_width and w > max_width:
        img = cv2.resize(img, (max_width, max(1, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
    return img


def encode_png(bgr: np.ndarray) -> bytes:
    """PNG bytes of a BGR image (what ``tkinter.PhotoImage(data=...)`` accepts without Pillow)."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:  # pragma: no cover - cv2 only fails on empty images
        raise ValueError("could not encode the frame")
    return buf.tobytes()
