"""Compressed screenshot of the region around the cursor (for vision-capable LLMs).

Used by :class:`~open_ai_hci.processors.ai.llm_router.LLMRouter` when ``llm.include_cursor_crop`` is on. It needs
Pillow (``pip install "open-ai-hci[vision]"``), which provides ``ImageGrab`` on Windows and macOS (and on Linux
with X11). Without Pillow or a display the function returns ``None`` and the router simply sends the text.
"""
from __future__ import annotations

import io
import logging
from collections.abc import Callable
from typing import Any

__all__ = ["crop_box", "capture_cursor_crop"]

logger = logging.getLogger("open_ai_hci")


def crop_box(x: float, y: float, size: int, screen: tuple[int, int]) -> tuple[int, int, int, int]:
    """Square ``size`` x ``size`` box centred on ``(x, y)``, slid back inside the screen (smaller screens shrink it)."""
    sw, sh = screen
    side_w, side_h = min(size, sw), min(size, sh)
    left = int(round(x)) - side_w // 2
    top = int(round(y)) - side_h // 2
    left = max(0, min(left, sw - side_w))
    top = max(0, min(top, sh - side_h))
    return left, top, left + side_w, top + side_h


def capture_cursor_crop(
    x: float,
    y: float,
    size: int = 512,
    screen: tuple[int, int] | None = None,
    *,
    quality: int = 70,
    grab: Callable[[tuple[int, int, int, int]], Any] | None = None,
) -> bytes | None:
    """JPEG bytes of the ``size`` x ``size`` screen region around ``(x, y)``, or ``None`` if capturing is impossible.

    Args:
        x, y: Cursor position in screen pixels.
        size: Side of the region; larger grabs are downscaled to it.
        screen: ``(width, height)`` of the screen (default: taken from the grab itself).
        quality: JPEG quality (70 keeps a 512 px crop around 30-60 KB).
        grab: ``callable(bbox) -> PIL.Image`` (default ``PIL.ImageGrab.grab``); tests inject a fake.
    """
    try:
        if grab is None:
            from PIL import ImageGrab

            def grab(bbox: tuple[int, int, int, int]) -> Any:
                return ImageGrab.grab(bbox=bbox, all_screens=False)

        box = crop_box(x, y, size, screen) if screen else (int(x) - size // 2, int(y) - size // 2, int(x) + size // 2, int(y) + size // 2)
        box = (max(0, box[0]), max(0, box[1]), box[2], box[3])
        img = grab(box).convert("RGB")
        if max(img.size) > size:
            img.thumbnail((size, size))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue()
    except Exception as exc:  # no Pillow, no display, permission denied (macOS screen recording)...
        logger.info("Cursor crop unavailable: %s", exc)
        return None
