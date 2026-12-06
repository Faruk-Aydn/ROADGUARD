"""Work order helpers shared by the detection status endpoint and the maintenance API."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.models.detection import Detection
from app.models.enums import DetectionStatus
from app.models.maintenance_record import MaintenanceRecord


def work_order_for(db: Session, detection_id: int) -> MaintenanceRecord | None:
    return db.execute(
        select(MaintenanceRecord).where(MaintenanceRecord.detection_id == detection_id)
    ).scalar_one_or_none()


def sync_work_order_status(db: Session, detection: Detection) -> None:
    """Mirror a detection status change onto its work order, if it has one."""
    record = work_order_for(db, detection.id)
    if record is None:
        return
    record.status = detection.status
    record.completed_at = utc_now() if detection.status == DetectionStatus.COMPLETED.value else None
