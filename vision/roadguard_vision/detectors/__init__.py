"""Road damage detectors package."""

from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector

__all__ = [
    "BaseDetector",
    "YoloRoadDamageDetector",
]
