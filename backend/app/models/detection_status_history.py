"""DetectionStatusHistory ORM model recording status transitions and review notes."""

from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now


class DetectionStatusHistory(Base):
    __tablename__ = "detection_status_history"
    __table_args__ = (
        CheckConstraint(
            "entry_type IN ('STATUS_CHANGE', 'REVIEW_NOTE')",
            name="entry_type_valid",
        ),
        CheckConstraint(
            "old_status IS NULL OR old_status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="old_status_valid",
        ),
        CheckConstraint(
            "new_status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="new_status_valid",
        ),
        Index("ix_detection_status_history_detection_changed", "detection_id", "changed_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    detection_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("detections.id", ondelete="CASCADE"),
        nullable=False,
    )
    entry_type: Mapped[str] = mapped_column(String(32), nullable=False)
    old_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    changed_by: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    changed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
