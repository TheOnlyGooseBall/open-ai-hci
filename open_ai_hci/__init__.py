"""open-ai-hci: modular, real-time Human-Computer Interaction for Python.

Fast by default (OpenCV + MediaPipe + geometry), AI by choice (optional plugins).

Five lines to a working touchless mouse::

    from open_ai_hci import HCIEngine

    hci = HCIEngine()
    hci.on("pinch_start", lambda event: print("Pinched!", event))
    hci.run(show_hud=True)

Architecture: ``Sensors -> Processors -> Actions`` connected by a typed event bus.
"""
from ._version import __version__
from .actions import AuditLog, BaseAction, OSKeyboardAction, OSMouseAction, WebSocketBridge
from .config import (
    PROFILES,
    AppsConfig,
    AuditConfig,
    CameraConfig,
    DwellConfig,
    FaceConfig,
    HandConfig,
    HCIConfig,
    HUDConfig,
    LLMConfig,
    MediaPipeConfig,
    MouseConfig,
    ObjectConfig,
    OnnxConfig,
    PluginsConfig,
    PoseConfig,
    ScreenConfig,
    SmoothingConfig,
    VoiceConfig,
    WebSocketConfig,
)
from .engine import FPSCounter, HCIEngine
from .event_bus import Event, EventBus, EventType
from .processors import (
    AppContextProcessor,
    BaseProcessor,
    DwellClickProcessor,
    EMAFilter,
    GestureRulesProcessor,
    KalmanFilter1D,
    OneEuroFilter,
    SmoothingProcessor,
)
from .processors.ai import BuiltinProvider, Intent, LLMRouter, MultimodalAgent, ONNXGestureClassifier, VoiceListener
from .sensors import BaseSensor, FaceSensor, HandSensor, ObjectSensor, PoseSensor
from .types import CursorState, DetectedObject, FaceData, FrameContext, HandData, HandLandmark, HeadPose, PoseData
from .ui import HUD, OverlayOptions

__all__ = [
    "__version__",
    # engine & events
    "HCIEngine", "FPSCounter", "Event", "EventBus", "EventType",
    # config
    "HCIConfig", "CameraConfig", "HandConfig", "FaceConfig", "PoseConfig", "SmoothingConfig",
    "MouseConfig", "ScreenConfig", "HUDConfig", "MediaPipeConfig", "OnnxConfig", "VoiceConfig", "LLMConfig", "ObjectConfig", "AppsConfig", "WebSocketConfig", "DwellConfig", "AuditConfig", "PluginsConfig", "PROFILES",
    # sensors
    "BaseSensor", "HandSensor", "FaceSensor", "PoseSensor", "ObjectSensor",
    # processors
    "BaseProcessor", "SmoothingProcessor", "GestureRulesProcessor", "AppContextProcessor", "DwellClickProcessor",
    "EMAFilter", "OneEuroFilter", "KalmanFilter1D",
    # optional AI plugins (import safely without their dependencies)
    "ONNXGestureClassifier", "MultimodalAgent", "VoiceListener", "Intent", "LLMRouter", "BuiltinProvider",
    # actions
    "BaseAction", "OSMouseAction", "OSKeyboardAction", "WebSocketBridge", "AuditLog",
    # ui
    "HUD", "OverlayOptions",
    # data types
    "FrameContext", "HandData", "FaceData", "PoseData", "CursorState", "HeadPose", "HandLandmark", "DetectedObject",
]
