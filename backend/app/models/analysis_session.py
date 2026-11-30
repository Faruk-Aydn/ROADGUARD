"""AnalysisSession ORM model tracking camera/video/demo runs and real metrics."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now
from app.models.enums import SessionStatus


class AnalysisSession(Base):
    __tablename__ = "analysis_sessions"
    __table_args__ = (
        CheckConstraint("source_type IN ('CAMERA', 'VIDEO', 'DEMO')", name="source_type_valid"),
        CheckConstraint(
            "status IN ('RUNNING', 'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED')",
            name="status_valid",
        ),
        CheckConstraint(
            "confidence_threshold > 0.0 AND confidence_threshold <= 1.0",
            name="confidence_threshold_range",
        ),
        CheckConstraint("frames_processed >= 0", name="frames_processed_non_negative"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=SessionStatus.RUNNING.value,
        index=True,
    )
    frames_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_by: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
