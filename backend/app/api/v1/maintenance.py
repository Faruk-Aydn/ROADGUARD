"""Maintenance work orders: one per detection, plus the role-scoped maintenance plan list."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.api.v1.detections import _get_detection_or_404, ensure_detection_access
from app.core.errors import AppError
from app.models.detection import Detection
from app.models.detection_status_history import DetectionStatusHistory
from app.models.enums import DetectionStatus, StatusHistoryEntryType
from app.models.maintenance_record import MaintenanceRecord
from app.models.user import User
from app.schemas.maintenance import (
    WorkOrderListItem,
    WorkOrderListResponse,
    WorkOrderResponse,
    WorkOrderSummary,
    WorkOrderUpsertRequest,
)
from app.services.detection_query import scope_condition
from app.services.work_orders import work_order_for

detection_router = APIRouter()
router = APIRouter()

_LOCAL_TZ = ZoneInfo("Europe/Istanbul")


def _today() -> date:
    return datetime.now(_LOCAL_TZ).date()


def _is_overdue(record: MaintenanceRecord, today: date) -> bool:
    return (
        record.status == DetectionStatus.PLANNED.value
        and record.planned_date is not None
        and record.planned_date < today
    )


def _user_names(db: Session, ids: set[int]) -> dict[int, str]:
    if not ids:
        return {}
    rows = db.execute(select(User.id, User.name).where(User.id.in_(ids))).all()
    return {uid: name for uid, name in rows}


def _serialize(record: MaintenanceRecord, names: dict[int, str], today: date) -> dict:
    return {
        "id": record.id,
        "detection_id": record.detection_id,
        "status": record.status,
        "team": record.team,
        "planned_date": record.planned_date,
        "estimated_cost": float(record.estimated_cost)
        if record.estimated_cost is not None
        else None,
        "actual_cost": float(record.actual_cost) if record.actual_cost is not None else None,
        "description": record.description,
        "created_by_name": names.get(record.created_by) if record.created_by else None,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "completed_at": record.completed_at,
        "overdue": _is_overdue(record, today),
    }


@detection_router.get("/{detection_id}/work-order", response_model=WorkOrderResponse | None)
def get_work_order(
    detection_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> WorkOrderResponse | None:
    detection = _get_detection_or_404(db, detection_id)
    ensure_detection_access(db, detection, current_user)
    record = work_order_for(db, detection.id)
    if record is None:
        return None
    names = _user_names(db, {record.created_by} if record.created_by else set())
    return WorkOrderResponse(**_serialize(record, names, _today()))


@detection_router.put("/{detection_id}/work-order", response_model=WorkOrderResponse)
def upsert_work_order(
    detection_id: int,
    payload: WorkOrderUpsertRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> WorkOrderResponse:
    """Create or update the detection's work order.

    Creating one on a detection still waiting for review moves it to PLANNED and writes
    the STATUS_CHANGE history entry, exactly like the manual status change.
    """
    detection = _get_detection_or_404(db, detection_id, for_update=True)
    ensure_detection_access(db, detection, current_user)
    if detection.status == DetectionStatus.INVALID.value:
        raise AppError(
            status_code=409,
            code="DETECTION_INVALID",
            message="Geçersiz işaretlenen tespit için iş emri açılamaz.",
        )

    record = work_order_for(db, detection.id)
    created = record is None
    if record is None:
        record = MaintenanceRecord(
            detection_id=detection.id,
            status=detection.status,
            created_by=current_user.id,
        )
        db.add(record)

    record.team = (payload.team or "").strip() or None
    record.planned_date = payload.planned_date
    record.estimated_cost = payload.estimated_cost
    record.actual_cost = payload.actual_cost
    record.description = (payload.description or "").strip() or None

    if detection.status == DetectionStatus.PENDING.value:
        detection.status = DetectionStatus.PLANNED.value
        parts = [
            p
            for p in (record.team, record.planned_date and record.planned_date.strftime("%d.%m.%Y"))
            if p
        ]
        db.add(
            DetectionStatusHistory(
                detection_id=detection.id,
                entry_type=StatusHistoryEntryType.STATUS_CHANGE.value,
                old_status=DetectionStatus.PENDING.value,
                new_status=DetectionStatus.PLANNED.value,
                changed_by=current_user.id,
                description="İş emri oluşturuldu" + (f": {', '.join(parts)}" if parts else ""),
            )
        )
    elif not created:
        db.add(
            DetectionStatusHistory(
                detection_id=detection.id,
                entry_type=StatusHistoryEntryType.REVIEW_NOTE.value,
                old_status=detection.status,
                new_status=detection.status,
                changed_by=current_user.id,
                description="İş emri güncellendi",
            )
        )
    record.status = detection.status
    db.commit()
    db.refresh(record)
    names = _user_names(db, {record.created_by} if record.created_by else set())
    return WorkOrderResponse(**_serialize(record, names, _today()))


@router.get("/work-orders", response_model=WorkOrderListResponse)
def list_work_orders(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    status: Annotated[Literal["open", "overdue", "completed", "all"], Query()] = "open",
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> WorkOrderListResponse:
    """Role-scoped maintenance plan: work orders with their detection, soonest first."""
    query = select(MaintenanceRecord, Detection).join(
        Detection, Detection.id == MaintenanceRecord.detection_id
    )
    scope = scope_condition(current_user)
    if scope is not None:
        query = query.where(scope)
    rows = db.execute(
        query.order_by(
            MaintenanceRecord.planned_date.asc().nulls_last(), MaintenanceRecord.id.asc()
        )
    ).all()

    today = _today()
    open_rows = [(r, d) for r, d in rows if r.status == DetectionStatus.PLANNED.value]
    summary = WorkOrderSummary(
        total=len(rows),
        open=len(open_rows),
        overdue=sum(1 for r, _ in open_rows if _is_overdue(r, today)),
        completed=sum(1 for r, _ in rows if r.status == DetectionStatus.COMPLETED.value),
        estimated_cost_open=round(sum(float(r.estimated_cost or 0) for r, _ in open_rows), 2),
        actual_cost_completed=round(
            sum(
                float(r.actual_cost or 0)
                for r, _ in rows
                if r.status == DetectionStatus.COMPLETED.value
            ),
            2,
        ),
    )

    def keep(r: MaintenanceRecord) -> bool:
        if status == "open":
            return r.status == DetectionStatus.PLANNED.value
        if status == "overdue":
            return _is_overdue(r, today)
        if status == "completed":
            return r.status == DetectionStatus.COMPLETED.value
        return True

    selected = [(r, d) for r, d in rows if keep(r)][:limit]
    names = _user_names(db, {r.created_by for r, _ in selected if r.created_by})
    items = [
        WorkOrderListItem(
            **_serialize(r, names, today),
            raw_class_name=d.raw_class_name,
            damage_type=d.damage_type,
            priority_level=d.priority_level,
            priority_score=d.priority_score,
            detected_at=d.detected_at,
            source_name=d.source_name,
            source_type=d.source_type,
        )
        for r, d in selected
    ]
    return WorkOrderListResponse(items=items, summary=summary)
