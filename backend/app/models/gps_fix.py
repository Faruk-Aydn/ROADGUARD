"""Live GPS fixes pushed by the phone during in-vehicle camera sessions.

Fixes are device-level (not tied to a session): a camera detection gets its location by
looking up the fix at its `detected_at` time. Accuracy/speed are kept for filtering/QA.
"""

from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Float, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now


class GpsFix(Base):
    __tablename__ = "gps_fixes"
    __table_args__ = (
        CheckConstraint("latitude BETWEEN -90 AND 90", name="latitude"),
        CheckConstraint("longitude BETWEEN -180 AND 180", name="longitude"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    speed_mps: Mapped[float | None] = mapped_column(Float, nullable=True)
