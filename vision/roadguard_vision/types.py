"""Framework-agnostic data types for RoadGuard computer vision pipeline."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class DamageType(StrEnum):
    """Canonical road damage categories exposed across the platform."""

    POTHOLE = "POTHOLE"
    CRACK = "CRACK"


class SourceType(StrEnum):
    """Supported image, video, and camera ingestion modes."""

    IMAGE = "IMAGE"
    CAMERA = "CAMERA"
    VIDEO = "VIDEO"
    DEMO = "DEMO"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel coordinates of a detected bounding box inside a video frame."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        """Return bounding box area in pixels."""
        return max(0, self.width) * max(0, self.height)


@dataclass(frozen=True, slots=True)
class Detection:
    """Single-frame object detection produced by a detector."""

    class_id: int
    raw_class_name: str
    damage_type: DamageType
    confidence: float
    bbox: BoundingBox


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    """Detection enriched with a persistent tracker ID."""

    track_id: int
    detection: Detection


@dataclass(frozen=True, slots=True)
class FrameMetrics:
    """Real measured frame-level timing and throughput metrics."""

    frame_index: int
    inference_ms: float
    total_ms: float
    fps: float


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Single decoded frame with source metadata ready for inference."""

    frame_index: int
    image: Any
    source_type: SourceType
    source_name: str
    captured_at_utc: datetime
    video_position_ms: int | None = None
    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True, slots=True)
class DamageEvent:
    """Deduplicated road damage event ready to be persisted with evidence."""

    event_key: str
    track_id: int | None
    damage_type: DamageType
    raw_class_name: str
    confidence: float
    bbox: BoundingBox
    frame_width: int
    frame_height: int
    detected_at_utc: datetime
    source_type: SourceType
    source_name: str
    video_position_ms: int | None = None
    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True, slots=True)
class FrameResult:
    """Full pipeline output for a single processed frame."""

    packet: FramePacket
    detections: tuple[Detection | TrackedDetection, ...]
    metrics: FrameMetrics
    new_events: tuple[DamageEvent, ...]
    annotated_image: Any = None
    # RecordedEvent objects (event + saved evidence paths) emitted on this frame.
    new_records: tuple[Any, ...] = ()
