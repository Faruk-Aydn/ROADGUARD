"""Pydantic response schemas for analysis sessions, detections, and authorized evidence."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalysisCreateResponse(BaseModel):
    session_id: int
    source_type: str
    source_name: str
    status: str
    confidence_threshold: float
    total_frames: int | None
    created_at: datetime


class AnalysisSessionResponse(BaseModel):
    id: int
    source_type: str
    source_name: str
    status: str
    confidence_threshold: float
    frames_processed: int
    total_frames: int | None
    progress_percent: float | None
    avg_fps: float | None
    avg_latency_ms: float | None
    detection_count: int
    cancellable: bool
    cancel_requested: bool
    pause_requested: bool = False
    realtime_replay: bool = False
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    latitude: float | None = None
    longitude: float | None = None
    location_source: str | None = None


class LiveSessionCreateRequest(BaseModel):
    camera_index: int = Field(default=0, ge=0, le=16)
    # Phone IP camera (in-vehicle), e.g. http://192.168.43.1:8080/video; overrides camera_index.
    stream_url: str | None = Field(default=None, max_length=240)
    confidence_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)


class LiveRecentEvent(BaseModel):
    event_key: str
    damage_type: str
    raw_class_name: str
    confidence: float
    detected_at_utc: str


class LiveStatusResponse(BaseModel):
    session: "AnalysisSessionResponse"
    streaming: bool
    frame_index: int | None = None
    fps: float | None = None
    inference_ms: float | None = None
    total_ms: float | None = None
    detections_in_frame: int = 0
    events_total: int = 0
    events_by_class: dict[str, int] = Field(default_factory=dict)
    recent_events: list[LiveRecentEvent] = Field(default_factory=list)
    paused: bool = False
    updated_at_utc: str | None = None


class RecordingPartResponse(BaseModel):
    name: str
    size_bytes: int
    url: str


class RecordingListResponse(BaseModel):
    session_id: int
    parts: list[RecordingPartResponse]


class AnalysisListResponse(BaseModel):
    items: list[AnalysisSessionResponse]
    total: int
    limit: int
    offset: int


class DetectionBBoxResponse(BaseModel):
    x: int
    y: int
    width: int
    height: int


class EvidenceLinksResponse(BaseModel):
    id: int
    original_url: str
    annotated_url: str
    thumbnail_url: str


class StatusHistoryItemResponse(BaseModel):
    id: int
    entry_type: str
    old_status: str | None
    new_status: str
    changed_by: int | None
    description: str | None
    changed_at: datetime


class DetectionListItemResponse(BaseModel):
    id: int
    event_key: str
    session_id: int | None
    track_id: int | None
    damage_type: str
    raw_class_name: str
    confidence: float
    priority_score: float
    priority_level: str
    bbox: DetectionBBoxResponse
    frame_width: int
    frame_height: int
    video_position_ms: int | None
    detected_at: datetime
    source_type: str
    source_name: str
    status: str
    evidence: EvidenceLinksResponse | None
    latest_history: StatusHistoryItemResponse | None = None
    latitude: float | None = None
    longitude: float | None = None


class NearbyDetectionItemResponse(DetectionListItemResponse):
    distance_m: float


class NearbyDetectionsResponse(BaseModel):
    """Other detections at the same damage point (within radius_m), newest first."""

    radius_m: float
    items: list[NearbyDetectionItemResponse]


class DetectionListResponse(BaseModel):
    items: list[DetectionListItemResponse]
    total: int
    limit: int
    offset: int


class DetectionStatusUpdateRequest(BaseModel):
    status: Literal["PENDING", "PLANNED", "COMPLETED", "INVALID"]
    description: str | None = Field(default=None, max_length=2000)


class DetectionNoteCreateRequest(BaseModel):
    description: str = Field(min_length=1, max_length=2000)


class AnalysisResultsResponse(BaseModel):
    session: AnalysisSessionResponse
    items: list[DetectionListItemResponse]
    total: int
    limit: int
    offset: int
    by_damage_type: dict[str, int]
    by_priority_level: dict[str, int]


class DetectionDetailResponse(DetectionListItemResponse):
    priority_breakdown: dict[str, Any]
    session: AnalysisSessionResponse | None
    status_history: list[StatusHistoryItemResponse]
