"""AnalysisSession ORM model tracking camera/video/demo runs and real metrics."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now
from app.models.enums import SessionStatus


class AnalysisSession(Base):
    __tablename__ = "analysis_sessions"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('IMAGE', 'CAMERA', 'VIDEO', 'DEMO')",
            name="source_type_valid",
        ),
        CheckConstraint(
            "status IN ("
            "'PENDING', 'QUEUED', 'PROCESSING', 'RUNNING', "
            "'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED', 'CANCELLED'"
            ")",
            name="status_valid",
        ),
        CheckConstraint(
            "confidence_threshold > 0.0 AND confidence_threshold <= 1.0",
            name="confidence_threshold_range",
        ),
        CheckConstraint("frames_processed >= 0", name="frames_processed_non_negative"),
        CheckConstraint(
            "total_frames IS NULL OR total_frames >= 0",
            name="total_frames_non_negative",
        ),
        CheckConstraint("attempt_count >= 0", name="attempt_count_non_negative"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_positive"),
        CheckConstraint(
            "(latitude IS NULL AND longitude IS NULL AND location_source IS NULL) OR "
            "(latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 "
            "AND location_source IN ('MANUAL', 'EXIF', 'GPX'))",
            name="location_pair",
        ),
        Index(
            "ix_analysis_sessions_queue_claim",
            "created_at",
            postgresql_where=text("status = 'QUEUED'"),
        ),
        Index("ix_analysis_sessions_started_by_created", "started_by", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    input_file_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    input_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    model_version_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=SessionStatus.PENDING.value,
        index=True,
    )
    frames_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    avg_fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pause_requested: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    # VIDEO played back at its recorded speed like a live camera (labeled "kayıt tekrarı").
    realtime_replay: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    locked_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    started_by: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # [[offset_seconds_from_video_start, lat, lon], ...] parsed from an uploaded GPX track.
    gps_track: Mapped[list[Any] | None] = mapped_column(JSONB, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
