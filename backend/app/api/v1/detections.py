"""Detection management: list/filter, CSV export, detail, status workflow, notes, history."""

import csv
import io
import math
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_settings_dep
from app.api.v1.analyses import (
    serialize_detection_item,
    serialize_history_item,
    serialize_session,
)
from app.core.config import Settings
from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.detection import Detection
from app.models.detection_status_history import DetectionStatusHistory
from app.models.enums import (
    DamageType,
    DetectionStatus,
    PriorityLevel,
    SourceType,
    StatusHistoryEntryType,
    UserRole,
)
from app.models.evidence import Evidence
from app.models.user import User
from app.schemas.analysis import (
    DetectionDetailResponse,
    DetectionListItemResponse,
    DetectionListResponse,
    DetectionNoteCreateRequest,
    DetectionStatusUpdateRequest,
    NearbyDetectionItemResponse,
    NearbyDetectionsResponse,
    StatusHistoryItemResponse,
)
from app.services.detection_query import DetectionFilters, apply_sort, build_conditions
from app.services.geo import EARTH_RADIUS_M, haversine_m
from app.services.priority_service import PriorityService
from app.services.work_orders import sync_work_order_status

router = APIRouter()

EXPORT_MAX_ROWS = 50_000
_CSV_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def ensure_detection_access(
    db: Session,
    detection: Detection,
    user: User,
) -> AnalysisSession | None:
    """Enforce ADMIN or owning OPERATOR access based on the detection's parent session."""
    session = db.get(AnalysisSession, detection.session_id) if detection.session_id else None
    if user.role != UserRole.ADMIN.value:
        if session is None or session.started_by != user.id:
            raise AppError(
                status_code=403,
                code="FORBIDDEN",
                message="Bu tespit kaydına erişim yetkiniz bulunmuyor.",
            )
    return session


def get_filters(
    damage_type: Annotated[DamageType | None, Query()] = None,
    priority_level: Annotated[PriorityLevel | None, Query()] = None,
    status: Annotated[DetectionStatus | None, Query()] = None,
    source_type: Annotated[SourceType | None, Query()] = None,
    date_from: Annotated[datetime | None, Query()] = None,
    date_to: Annotated[datetime | None, Query()] = None,
    min_confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    has_gps: Annotated[bool | None, Query()] = None,
    session_id: Annotated[int | None, Query(ge=1)] = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
) -> DetectionFilters:
    """Parse shared detection filter query parameters."""
    if date_from and date_to and date_from > date_to:
        raise AppError(
            status_code=422,
            code="INVALID_DATE_RANGE",
            message="Başlangıç tarihi bitiş tarihinden sonra olamaz.",
        )
    return DetectionFilters(
        damage_type=damage_type.value if damage_type else None,
        priority_level=priority_level.value if priority_level else None,
        status=status.value if status else None,
        source_type=source_type.value if source_type else None,
        date_from=date_from,
        date_to=date_to,
        min_confidence=min_confidence,
        has_gps=has_gps,
        session_id=session_id,
        search=q,
    )


def load_related(
    db: Session, det_ids: list[int]
) -> tuple[dict[int, Evidence], dict[int, DetectionStatusHistory]]:
    if not det_ids:
        return {}, {}
    evidence_rows = (
        db.execute(select(Evidence).where(Evidence.detection_id.in_(det_ids))).scalars().all()
    )
    history_rows = (
        db.execute(
            select(DetectionStatusHistory)
            .where(DetectionStatusHistory.detection_id.in_(det_ids))
            .order_by(DetectionStatusHistory.changed_at.desc(), DetectionStatusHistory.id.desc())
        )
        .scalars()
        .all()
    )
    latest: dict[int, DetectionStatusHistory] = {}
    for hist in history_rows:
        latest.setdefault(hist.detection_id, hist)
    return {ev.detection_id: ev for ev in evidence_rows}, latest


def _get_detection_or_404(db: Session, detection_id: int, *, for_update: bool = False) -> Detection:
    query = select(Detection).where(Detection.id == detection_id)
    if for_update:
        query = query.with_for_update()
    detection = db.execute(query).scalar_one_or_none()
    if detection is None:
        raise AppError(
            status_code=404,
            code="DETECTION_NOT_FOUND",
            message="Tespit kaydı bulunamadı.",
        )
    return detection


def _history_items(db: Session, detection_id: int) -> list[StatusHistoryItemResponse]:
    rows = (
        db.execute(
            select(DetectionStatusHistory)
            .where(DetectionStatusHistory.detection_id == detection_id)
            .order_by(DetectionStatusHistory.changed_at.asc(), DetectionStatusHistory.id.asc())
        )
        .scalars()
        .all()
    )
    return [item for item in (serialize_history_item(h) for h in rows) if item is not None]


@router.get("", response_model=DetectionListResponse)
def list_detections(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
    sort_by: Annotated[
        Literal["detected_at", "priority_score", "confidence", "id"], Query()
    ] = "detected_at",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DetectionListResponse:
    """Return a role-scoped, filtered, sorted, paginated detection list."""
    conditions = build_conditions(current_user, filters)
    total = int(db.execute(select(func.count(Detection.id)).where(*conditions)).scalar_one())
    detections = (
        db.execute(
            apply_sort(select(Detection).where(*conditions), sort_by, sort_dir)
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    evidence_by_det, history_by_det = load_related(db, [d.id for d in detections])
    return DetectionListResponse(
        items=[
            serialize_detection_item(d, evidence_by_det.get(d.id), history_by_det.get(d.id))
            for d in detections
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


def _csv_safe(value: object) -> str:
    """Render a CSV cell and neutralize spreadsheet formula injection."""
    if value is None:
        return ""
    text = value.isoformat() if isinstance(value, datetime) else str(value)
    if text.startswith(_CSV_INJECTION_PREFIXES):
        return "'" + text
    return text


_CSV_HEADER = [
    "id",
    "hasar_turu",
    "hasar_sinifi",
    "guven_yuzde",
    "oncelik_puani",
    "oncelik_seviyesi",
    "durum",
    "tespit_zamani_tr",
    "enlem",
    "boylam",
    "kaynak_turu",
    "kaynak_adi",
    "analiz_id",
    "video_konumu_ms",
]
# Turkish Excel expects ';' as list separator and ',' as decimal mark.
_CSV_DELIMITER = ";"
_CSV_TZ = ZoneInfo("Europe/Istanbul")
_CSV_LABELS = {
    "POTHOLE": "Çukur",
    "CRACK": "Çatlak",
    "pothole": "Çukur",
    "longitudinal_crack": "Boyuna çatlak",
    "transverse_crack": "Enine çatlak",
    "alligator_crack": "Timsah sırtı çatlak",
    "CRITICAL": "Kritik",
    "HIGH": "Yüksek",
    "MEDIUM": "Orta",
    "LOW": "Düşük",
    "PENDING": "İncelenecek",
    "PLANNED": "Bakım Planlandı",
    "COMPLETED": "Tamamlandı",
    "INVALID": "Geçersiz",
    "IMAGE": "Görsel",
    "VIDEO": "Video",
    "CAMERA": "Kamera",
    "DEMO": "DEMO",
}


def _tr_decimal(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _tr_label(value: str) -> str:
    return _CSV_LABELS.get(value, value)


def _tr_datetime(value: datetime) -> str:
    aware = value if value.tzinfo else value.replace(tzinfo=UTC)
    return aware.astimezone(_CSV_TZ).strftime("%d.%m.%Y %H:%M:%S")


@router.get("/export")
def export_detections_csv(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
) -> StreamingResponse:
    """Stream role-scoped filtered detections as UTF-8 (BOM) CSV for spreadsheet tools."""
    conditions = build_conditions(current_user, filters)
    rows = (
        db.execute(
            apply_sort(select(Detection).where(*conditions), "detected_at", "desc").limit(
                EXPORT_MAX_ROWS
            )
        )
        .scalars()
        .all()
    )

    def _generate() -> Iterator[str]:
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=_CSV_DELIMITER)
        buffer.write("﻿")
        writer.writerow(_CSV_HEADER)
        for d in rows:
            writer.writerow(
                [
                    _csv_safe(v)
                    for v in (
                        d.id,
                        _tr_label(d.damage_type),
                        _tr_label(d.raw_class_name),
                        _tr_decimal(d.confidence * 100, 1),
                        _tr_decimal(d.priority_score, 2),
                        _tr_label(d.priority_level),
                        _tr_label(d.status),
                        _tr_datetime(d.detected_at),
                        _tr_decimal(d.latitude, 6),
                        _tr_decimal(d.longitude, 6),
                        _tr_label(d.source_type),
                        d.source_name,
                        d.session_id,
                        d.video_position_ms,
                    )
                ]
            )
            if buffer.tell() > 64_000:
                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate(0)
        yield buffer.getvalue()

    stamp = datetime.now(_CSV_TZ).strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        _generate(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="roadguard_tespitler_{stamp}.csv"',
            "Cache-Control": "private, no-store",
        },
    )


@router.get("/{detection_id}", response_model=DetectionDetailResponse)
def get_detection_detail(
    detection_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DetectionDetailResponse:
    """Return detection metadata, priority breakdown, evidence URLs, and status history."""
    detection = _get_detection_or_404(db, detection_id)
    session = ensure_detection_access(db, detection, current_user)
    evidence_by_det, latest_by_det = load_related(db, [detection.id])

    session_response = None
    if session is not None:
        det_count = int(
            db.execute(
                select(func.count(Detection.id)).where(Detection.session_id == session.id)
            ).scalar_one()
        )
        session_response = serialize_session(session, detection_count=det_count)

    base: DetectionListItemResponse = serialize_detection_item(
        detection, evidence_by_det.get(detection.id), latest_by_det.get(detection.id)
    )
    return DetectionDetailResponse(
        **base.model_dump(),
        priority_breakdown=detection.priority_breakdown,
        session=session_response,
        status_history=_history_items(db, detection.id),
    )


NEARBY_MAX_ITEMS = 50


@lru_cache(maxsize=4)
def _recurrence_radius_m(config_path: Path) -> float:
    return float(PriorityService.from_yaml(config_path).config.recurrence.radius_m)


@router.get("/{detection_id}/nearby", response_model=NearbyDetectionsResponse)
def get_nearby_detections(
    detection_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> NearbyDetectionsResponse:
    """Detections at the same damage point: within the recurrence radius, any time.

    Uses the same radius as recurrence scoring (config/priority.yaml) so the list explains
    the recurrence component of the priority score. Scoped to what the caller may see.
    """
    detection = _get_detection_or_404(db, detection_id)
    ensure_detection_access(db, detection, current_user)
    radius = _recurrence_radius_m(settings.resolved_priority_config_path)
    if detection.latitude is None or detection.longitude is None:
        return NearbyDetectionsResponse(radius_m=radius, items=[])

    lat, lon = detection.latitude, detection.longitude
    dlat = math.degrees(radius / EARTH_RADIUS_M)
    dlon = math.degrees(radius / (EARTH_RADIUS_M * max(math.cos(math.radians(lat)), 1e-6)))
    candidates = (
        db.execute(
            select(Detection)
            .where(
                *build_conditions(current_user, DetectionFilters()),
                Detection.id != detection.id,
                Detection.latitude.between(lat - dlat, lat + dlat),
                Detection.longitude.between(lon - dlon, lon + dlon),
            )
            .order_by(Detection.detected_at.desc(), Detection.id.desc())
            .limit(NEARBY_MAX_ITEMS * 4)
        )
        .scalars()
        .all()
    )
    nearby = [
        (d, dist)
        for d in candidates
        if (dist := haversine_m(lat, lon, d.latitude, d.longitude)) <= radius  # type: ignore[arg-type]
    ][:NEARBY_MAX_ITEMS]
    evidence_by_det, history_by_det = load_related(db, [d.id for d, _ in nearby])
    return NearbyDetectionsResponse(
        radius_m=radius,
        items=[
            NearbyDetectionItemResponse(
                **serialize_detection_item(
                    d, evidence_by_det.get(d.id), history_by_det.get(d.id)
                ).model_dump(),
                distance_m=round(dist, 1),
            )
            for d, dist in nearby
        ],
    )


@router.get("/{detection_id}/history", response_model=list[StatusHistoryItemResponse])
def get_detection_history(
    detection_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[StatusHistoryItemResponse]:
    """Return chronological status changes and review notes for a detection."""
    detection = _get_detection_or_404(db, detection_id)
    ensure_detection_access(db, detection, current_user)
    return _history_items(db, detection.id)


@router.patch("/{detection_id}/status", response_model=DetectionDetailResponse)
def update_detection_status(
    detection_id: int,
    payload: DetectionStatusUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DetectionDetailResponse:
    """Change maintenance status atomically together with a STATUS_CHANGE history entry."""
    detection = _get_detection_or_404(db, detection_id, for_update=True)
    ensure_detection_access(db, detection, current_user)
    if detection.status == payload.status:
        raise AppError(
            status_code=409,
            code="STATUS_UNCHANGED",
            message="Tespit zaten bu durumda.",
        )

    old_status = detection.status
    detection.status = payload.status
    sync_work_order_status(db, detection)
    db.add(
        DetectionStatusHistory(
            detection_id=detection.id,
            entry_type=StatusHistoryEntryType.STATUS_CHANGE.value,
            old_status=old_status,
            new_status=payload.status,
            changed_by=current_user.id,
            description=(payload.description or "").strip() or None,
        )
    )
    db.commit()
    return get_detection_detail(detection_id, current_user, db)


@router.post(
    "/{detection_id}/notes",
    response_model=StatusHistoryItemResponse,
    status_code=201,
)
def add_detection_note(
    detection_id: int,
    payload: DetectionNoteCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> StatusHistoryItemResponse:
    """Append a REVIEW_NOTE entry to the detection history without changing its status."""
    detection = _get_detection_or_404(db, detection_id)
    ensure_detection_access(db, detection, current_user)
    description = payload.description.strip()
    if not description:
        raise AppError(status_code=422, code="EMPTY_NOTE", message="Not boş olamaz.")
    note = DetectionStatusHistory(
        detection_id=detection.id,
        entry_type=StatusHistoryEntryType.REVIEW_NOTE.value,
        old_status=detection.status,
        new_status=detection.status,
        changed_by=current_user.id,
        description=description,
    )
    db.add(note)
    db.commit()
    db.refresh(note)
    item = serialize_history_item(note)
    assert item is not None
    return item
