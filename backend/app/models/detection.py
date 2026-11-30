"""Detection ORM model representing deduplicated road damage events."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now
from app.models.enums import DetectionStatus


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint("damage_type IN ('POTHOLE', 'CRACK')", name="damage_type_valid"),
        CheckConstraint(
            "priority_level IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')",
            name="priority_level_valid",
        ),
        CheckConstraint(
            "source_type IN ('IMAGE', 'CAMERA', 'VIDEO', 'DEMO')",
            name="source_type_valid",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="status_valid",
        ),
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="confidence_range"),
        CheckConstraint(
            "priority_score >= 0.0 AND priority_score <= 100.0",
            name="priority_score_range",
        ),
        CheckConstraint("bbox_width > 0 AND bbox_height > 0", name="bbox_dimensions_positive"),
        CheckConstraint("frame_width > 0 AND frame_height > 0", name="frame_dimensions_positive"),
        CheckConstraint(
            "latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)",
            name="latitude_range",
        ),
        CheckConstraint(
            "longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)",
            name="longitude_range",
        ),
        Index(
            "ix_detections_lat_lon",
            "latitude",
            "longitude",
            postgresql_where=text("latitude IS NOT NULL AND longitude IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_key: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    session_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("analysis_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    damage_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    raw_class_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    priority_score: Mapped[float] = mapped_column(Float, nullable=False)
    priority_level: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    priority_breakdown: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    bbox_x: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_y: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_width: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_height: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_width: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_height: Mapped[int] = mapped_column(Integer, nullable=False)
    video_position_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=DetectionStatus.PENDING.value,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
    )
