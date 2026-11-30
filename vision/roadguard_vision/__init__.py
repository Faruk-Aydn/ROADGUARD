"""RoadGuard independent computer vision package."""

from roadguard_vision.config import (
    ClassMappingEntry,
    ModelClassesConfig,
    ModelClassMismatchError,
    PipelineConfig,
    load_model_classes_config,
    validate_model_names,
)
from roadguard_vision.types import (
    BoundingBox,
    DamageEvent,
    DamageType,
    Detection,
    FrameMetrics,
    SourceType,
    TrackedDetection,
)

__all__ = [
    "BoundingBox",
    "ClassMappingEntry",
    "DamageEvent",
    "DamageType",
    "Detection",
    "FrameMetrics",
    "ModelClassMismatchError",
    "ModelClassesConfig",
    "PipelineConfig",
    "SourceType",
    "TrackedDetection",
    "load_model_classes_config",
    "validate_model_names",
]
