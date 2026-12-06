"""Background object detection (MediaPipe ObjectDetector). Disabled by default.

Detects everyday objects behind or around the user (cup, laptop, phone, ...) with EfficientDet-Lite0 and
publishes them as ``objects_detected`` events and ``ctx.objects``. The LLM router adds them to its context, so
a command such as "what is behind me" can be answered with what the camera actually sees.

It is the heaviest of the models, so it runs only on every ``ObjectConfig.every_n_frames``-th processed
frame (default 3) and the previous result is reused in between (so overlays do not flicker).
"""
from __future__ import annotations

from typing import Any

from ..config import ObjectConfig
from ..types import DetectedObject, FrameContext
from ._mediapipe import create_object_backend
from .base import BaseSensor

__all__ = ["ObjectSensor"]


class ObjectSensor(BaseSensor):
    """Fills ``ctx.objects`` with :class:`~open_ai_hci.types.DetectedObject` and emits ``objects_detected``.

    Args:
        config: Overrides ``engine.config.object``.
        backend: Inject a detector (anything with ``detect(rgb, ts_ms) -> list[RawObject]`` and ``close()``).

    Emits ``objects_detected(objects=[{"label": ..., "score": ..., "bbox": [x, y, w, h]}], count=n)`` whenever a
    detection pass finds a different set of labels than the previous one (so a still scene is not re-announced
    every pass), and once with an empty list when everything disappears.
    """

    name = "object"

    def __init__(self, config: ObjectConfig | None = None, *, backend: Any = None) -> None:
        super().__init__()
        self._cfg = config
        self._backend = backend
        self._last: list[DetectedObject] = []
        self._last_signature: tuple[str, ...] = ()
        self._passes = 0

    @property
    def cfg(self) -> ObjectConfig:
        return self._cfg if self._cfg is not None else self.config.object

    def setup(self) -> None:
        if self._backend is None:
            self._backend = create_object_backend(self.cfg, self.config.mediapipe)

    def process(self, ctx: FrameContext) -> None:
        cfg = self.cfg
        run = self._passes % max(1, cfg.every_n_frames) == 0
        self._passes += 1
        if run:
            self._last = self._detect(ctx)
            signature = tuple(sorted(o.label for o in self._last))
            if signature != self._last_signature:
                self._last_signature = signature
                self.emit("objects_detected", objects=[o.to_dict() for o in self._last], count=len(self._last))
        ctx.objects = list(self._last)

    def _detect(self, ctx: FrameContext) -> list[DetectedObject]:
        cfg = self.cfg
        ignore = {name.lower() for name in cfg.ignore_labels}
        allow = {name.lower() for name in cfg.allow_labels}
        found: list[DetectedObject] = []
        for raw in sorted(self._backend.detect(ctx.rgb, int(ctx.timestamp * 1000)), key=lambda r: -r.score):
            label = raw.label.lower()
            if label in ignore or (allow and label not in allow) or raw.score < cfg.score_threshold:
                continue
            found.append(DetectedObject(raw.label, float(raw.score), tuple(int(v) for v in raw.bbox)))  # type: ignore[arg-type]
            if len(found) >= cfg.max_results:
                break
        return found

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._last, self._last_signature, self._passes = [], (), 0
