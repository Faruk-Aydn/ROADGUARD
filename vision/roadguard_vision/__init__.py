"""RoadGuard independent computer vision package."""

from roadguard_vision.config import (
    ClassMappingEntry,
    ModelClassesConfig,
    ModelClassMismatchError,
    PipelineConfig,
    compute_file_sha256,
    load_model_classes_config,
    resolve_device,
    validate_model_names,
)
from roadguard_vision.detectors import BaseDetector, YoloRoadDamageDetector
from roadguard_vision.errors import (
    DeviceUnavailableError,
    ModelHashMismatchError,
    ModelUnavailableError,
    SourceOpenError,
    VisionError,
)
from roadguard_vision.sources import CameraSource, FrameSource, ImageSource, VideoFileSource
from roadguard_vision.types import (
    BoundingBox,
    DamageEvent,
    DamageType,
    Detection,
    FrameMetrics,
    FramePacket,
    FrameResult,
    SourceType,
    TrackedDetection,
)

__all__ = [
    "BaseDetector",
    "BoundingBox",
    "CameraSource",
    "ClassMappingEntry",
    "DamageEvent",
    "DamageType",
    "Detection",
    "DeviceUnavailableError",
    "FrameMetrics",
    "FramePacket",
    "FrameResult",
    "FrameSource",
    "ImageSource",
    "ModelClassMismatchError",
    "ModelClassesConfig",
    "ModelHashMismatchError",
    "ModelUnavailableError",
    "PipelineConfig",
    "SourceOpenError",
    "SourceType",
    "TrackedDetection",
    "VideoFileSource",
    "VisionError",
    "YoloRoadDamageDetector",
    "compute_file_sha256",
    "load_model_classes_config",
    "resolve_device",
    "validate_model_names",
]
