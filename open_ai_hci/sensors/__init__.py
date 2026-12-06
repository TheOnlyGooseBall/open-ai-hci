"""Pluggable input sensors."""
from .base import BaseSensor
from .face_sensor import FaceSensor
from .hand_sensor import HandSensor
from .object_sensor import ObjectSensor
from .pose_sensor import PoseSensor

__all__ = ["BaseSensor", "HandSensor", "FaceSensor", "PoseSensor", "ObjectSensor"]
