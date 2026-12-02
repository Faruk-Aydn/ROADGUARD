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
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    latitude: float | None = None
    longitude: float | None = None
    location_source: str | None = None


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
