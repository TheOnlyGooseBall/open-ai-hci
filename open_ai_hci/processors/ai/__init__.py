"""OPTIONAL AI plugins.

Nothing here is imported by the core pipeline, and importing this package never
requires ``onnxruntime`` / ``torch`` / Whisper: each plugin imports its heavy
dependency lazily and degrades gracefully with an install hint::

    pip install "open-ai-hci[ai]"       # onnxruntime + websockets
    pip install "open-ai-hci[voice]"    # faster-whisper + sounddevice
"""
from .multimodal_agent import DEFAULT_PHRASES, Intent, MultimodalAgent, VoiceListener, parse_intent
from .onnx_classifier import ONNXGestureClassifier

__all__ = [
    "ONNXGestureClassifier",
    "MultimodalAgent",
    "VoiceListener",
    "Intent",
    "parse_intent",
    "DEFAULT_PHRASES",
]
