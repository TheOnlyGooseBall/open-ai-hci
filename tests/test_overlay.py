"""Overlay drawing shared by the HUD and the GUI's Live Camera View."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import make_ctx, make_hand

from open_ai_hci.types import DetectedObject, PoseData
from open_ai_hci.ui import HUD, OverlayOptions, render_live_frame
from open_ai_hci.ui.hud import CYAN, pinch_color
from open_ai_hci.ui.overlay import LEFT_COLOR, OBJECT_COLOR, POSE_COLOR, RIGHT_COLOR, encode_png, hand_color


def has_color(img, color, tol=0):
    diff = np.abs(img.astype(int) - np.array(color)).max(axis=2)
    return bool((diff <= tol).any())


def scene(hands=("Right", "Left"), poses=True, objects=True):
    hs = []
    for side in hands:
        h = make_hand(index_px=(500 if side == "Left" else 900, 300), thumb_px=(500 if side == "Left" else 900, 400), handedness=side)
        hs.append(h)
    ctx = make_ctx(hands=hs)
    if poses:
        lm = np.zeros((33, 3))
        lm[:, 0] = np.linspace(0.3, 0.7, 33)
        lm[:, 1] = np.linspace(0.2, 0.9, 33)
        ctx.poses = [PoseData(0, lm, np.ones(33), ctx.width, ctx.height)]
    if objects:
        ctx.objects = [DetectedObject("cup", 0.87, (100, 100, 150, 120))]
    ctx.pinch_status = "OPEN"
    return ctx


def test_hand_colours_are_distinct_per_side():
    assert hand_color("Left") == LEFT_COLOR and hand_color("Right") == RIGHT_COLOR
    assert LEFT_COLOR != RIGHT_COLOR != POSE_COLOR != OBJECT_COLOR
    assert hand_color("?") not in (LEFT_COLOR, RIGHT_COLOR)


def test_every_layer_is_drawn_by_default():
    img = render_live_frame(scene(), max_width=0)
    for color in (LEFT_COLOR, RIGHT_COLOR, POSE_COLOR, OBJECT_COLOR):
        assert has_color(img, color)


@pytest.mark.parametrize(
    "off,gone,kept",
    [
        ({"left_hand": False}, [LEFT_COLOR], [RIGHT_COLOR, POSE_COLOR, OBJECT_COLOR]),
        ({"right_hand": False}, [RIGHT_COLOR], [LEFT_COLOR]),
        ({"pose": False}, [POSE_COLOR], [LEFT_COLOR, RIGHT_COLOR]),
        ({"objects": False}, [OBJECT_COLOR], [POSE_COLOR]),
    ],
)
def test_layers_can_be_switched_off(off, gone, kept):
    img = render_live_frame(scene(), OverlayOptions(cursor=False).with_(**off), max_width=0)
    assert not any(has_color(img, c) for c in gone)
    assert all(has_color(img, c) for c in kept)


def test_render_does_not_touch_the_source_frame_and_downscales():
    ctx = scene()
    before = ctx.frame.copy()
    img = render_live_frame(ctx, max_width=640)
    assert np.array_equal(ctx.frame, before)
    assert img.shape == (360, 640, 3)
    assert render_live_frame(ctx, max_width=0).shape == ctx.frame.shape


def test_object_label_shows_the_confidence_percentage():
    ctx = scene(hands=(), poses=False)
    plain = render_live_frame(ctx, OverlayOptions(objects=False), max_width=0)
    boxed = render_live_frame(ctx, max_width=0)
    assert (boxed != plain).any()
    # the label sits above the box: pixels exist in the strip over y=100
    assert has_color(boxed[80:100, 100:260], OBJECT_COLOR)


def test_cursor_target_uses_the_pinch_colour():
    ctx = scene(hands=("Right",), poses=False, objects=False)
    ctx.pinch_status = "HOLDING CLICK"
    img = render_live_frame(ctx, OverlayOptions(left_hand=False, right_hand=True), max_width=0)
    assert has_color(img, pinch_color("HOLDING CLICK"))
    none = render_live_frame(ctx, OverlayOptions(cursor=False), max_width=0)
    assert not has_color(none, pinch_color("HOLDING CLICK"))


def test_zoom_has_its_own_colour_and_empty_scenes_draw_nothing():
    assert pinch_color("ZOOM") == CYAN
    ctx = make_ctx()
    assert not render_live_frame(ctx, max_width=0).any()


def test_hud_skeleton_uses_the_shared_overlay():
    from open_ai_hci import HUDConfig

    ctx = scene()
    HUD(HUDConfig(show_skeleton=True), headless=True).draw(ctx)
    assert has_color(ctx.frame, LEFT_COLOR) and has_color(ctx.frame, RIGHT_COLOR) and has_color(ctx.frame, OBJECT_COLOR)


def test_encode_png_round_trips():
    import cv2

    img = render_live_frame(scene(), max_width=320)
    data = encode_png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(back, img)
