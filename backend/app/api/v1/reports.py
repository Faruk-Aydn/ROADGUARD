"""PDF damage report over the same role-scoped filters as the detection list / CSV export."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_storage_service
from app.api.v1.detections import get_filters
from app.models.detection import Detection
from app.models.enums import DetectionStatus
from app.models.evidence import Evidence
from app.models.maintenance_record import MaintenanceRecord
from app.models.user import User
from app.services.detection_query import DetectionFilters, build_conditions
from app.services.pdf_report import (
    CLASS_LABELS,
    PRIORITY_LABELS,
    EvidenceItem,
    ReportData,
    ReportRow,
    build_detection_report,
    describe_filters,
    plain_date,
)
from app.services.storage_service import StorageService

router = APIRouter()

_TZ = ZoneInfo("Europe/Istanbul")
_PRIORITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
_STATUS_ORDER = ["PENDING", "PLANNED", "COMPLETED", "INVALID"]


def _grouped(db: Session, column, conditions, order: list[str] | None = None) -> dict[str, int]:  # noqa: ANN001
    rows = db.execute(
        select(column, func.count(Detection.id)).where(*conditions).group_by(column)
    ).all()
    counts = {str(k): int(n) for k, n in rows}
    if order:
        return {k: counts[k] for k in order if counts.get(k)}
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


@router.get("/detections.pdf")
async def detections_pdf_report(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    storage: Annotated[StorageService, Depends(get_storage_service)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
    limit: Annotated[int, Query(ge=1, le=500)] = 150,
    evidence_count: Annotated[int, Query(ge=0, le=12)] = 6,
) -> Response:
    """Summary + top-priority evidence + detection list as a Turkish A4 PDF."""
    conditions = build_conditions(current_user, filters)
    total = int(db.execute(select(func.count(Detection.id)).where(*conditions)).scalar_one())
    detections = (
        db.execute(
            select(Detection)
            .where(*conditions)
            .order_by(Detection.priority_score.desc(), Detection.detected_at.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )
    ids = [d.id for d in detections]
    orders = (
        {
            r.detection_id: r
            for r in db.execute(
                select(MaintenanceRecord).where(MaintenanceRecord.detection_id.in_(ids))
            ).scalars()
        }
        if ids
        else {}
    )

    today = datetime.now(_TZ).date()
    scoped_orders = (
        db.execute(
            select(MaintenanceRecord)
            .join(Detection, Detection.id == MaintenanceRecord.detection_id)
            .where(*conditions)
        )
        .scalars()
        .all()
    )
    open_orders = [r for r in scoped_orders if r.status == DetectionStatus.PLANNED.value]
    work_orders = {
        "open": len(open_orders),
        "overdue": sum(1 for r in open_orders if r.planned_date and r.planned_date < today),
        "estimated_cost_open": float(sum(r.estimated_cost or 0 for r in open_orders)),
    }

    evidence_items: list[EvidenceItem] = []
    by_frame: dict[tuple, EvidenceItem] = {}  # one frame can hold several detections
    if evidence_count and ids:
        ev_rows = {
            e.detection_id: e
            for e in db.execute(select(Evidence).where(Evidence.detection_id.in_(ids))).scalars()
        }
        for d in detections:
            ev = ev_rows.get(d.id)
            if ev is None:
                continue
            try:
                path = storage.resolve_relative_path(ev.annotated_image_path)
            except Exception:  # noqa: BLE001 - path outside storage root: skip
                continue
            if not path.is_file():
                continue
            label = (
                f"#{d.id} {CLASS_LABELS.get(d.raw_class_name, d.raw_class_name)} "
                f"({PRIORITY_LABELS.get(d.priority_level, d.priority_level)} "
                f"{d.priority_score:.0f})"
            )
            frame_key = (d.session_id, d.video_position_ms) if d.session_id else (str(path),)
            existing = by_frame.get(frame_key)
            if existing is not None:
                existing.caption = existing.caption.replace(" · Kaynak:", f", {label} · Kaynak:")
                continue
            if len(evidence_items) >= evidence_count:
                continue
            item = EvidenceItem(
                detection_id=d.id, image_path=path, caption=f"{label} · Kaynak: {d.source_name}"
            )
            by_frame[frame_key] = item
            evidence_items.append(item)

    def _wo_text(det_id: int) -> str | None:
        r = orders.get(det_id)
        if r is None:
            return None
        return " · ".join(p for p in (r.team, plain_date(r.planned_date)) if p) or "İş emri var"

    data = ReportData(
        generated_by=current_user.name,
        generated_at=datetime.now(_TZ),
        filters=describe_filters(
            damage_type=filters.damage_type,
            priority_level=filters.priority_level,
            status=filters.status,
            source_type=filters.source_type,
            date_from=filters.date_from,
            date_to=filters.date_to,
            min_confidence=filters.min_confidence,
            has_gps=filters.has_gps,
            search=filters.search,
        ),
        total=total,
        by_priority=_grouped(db, Detection.priority_level, conditions, _PRIORITY_ORDER),
        by_status=_grouped(db, Detection.status, conditions, _STATUS_ORDER),
        by_class=_grouped(db, Detection.raw_class_name, conditions),
        demo_count=int(
            db.execute(
                select(func.count(Detection.id)).where(*conditions, Detection.source_type == "DEMO")
            ).scalar_one()
        ),
        rows=[
            ReportRow(
                id=d.id,
                raw_class_name=d.raw_class_name,
                priority_level=d.priority_level,
                priority_score=d.priority_score,
                status=d.status,
                confidence=d.confidence,
                detected_at=d.detected_at,
                latitude=d.latitude,
                longitude=d.longitude,
                source_type=d.source_type,
                source_name=d.source_name,
                work_order=_wo_text(d.id),
            )
            for d in detections
        ],
        work_orders=work_orders,
        evidence=evidence_items,
    )
    pdf = await run_in_threadpool(build_detection_report, data)
    stamp = datetime.now(_TZ).strftime("%Y%m%d_%H%M%S")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="roadguard_hasar_raporu_{stamp}.pdf"',
            "Cache-Control": "private, no-store",
        },
    )
