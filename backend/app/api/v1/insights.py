"""Aggregate endpoints for dashboard, reports, and map (role-scoped, real DB data only)."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.api.v1.analyses import serialize_detection_item
from app.api.v1.detections import get_filters, load_related
from app.models.detection import Detection
from app.models.enums import DetectionStatus, PriorityLevel
from app.models.evidence import Evidence
from app.models.user import User
from app.schemas.analysis import DetectionListItemResponse
from app.services.detection_query import DetectionFilters, apply_sort, build_conditions

dashboard_router = APIRouter()
map_router = APIRouter()

DISPLAY_TIMEZONE = "Europe/Istanbul"
MAP_MAX_MARKERS = 5_000
_OPEN_STATUSES = (DetectionStatus.PENDING.value, DetectionStatus.PLANNED.value)


class DashboardSummaryResponse(BaseModel):
    total: int
    critical_open: int
    by_status: dict[str, int]
    by_damage_type: dict[str, int]
    by_priority_level: dict[str, int]
    completion_rate: float | None
    with_gps: int
    without_gps: int
    avg_confidence: float | None
    demo_count: int
    recent: list[DetectionListItemResponse]
    critical: list[DetectionListItemResponse]


class TrendPoint(BaseModel):
    bucket_start: str
    total: int
    by_damage_type: dict[str, int]


class TrendsResponse(BaseModel):
    bucket: Literal["day", "week", "month"]
    timezone: str
    points: list[TrendPoint]


class MapIncident(BaseModel):
    id: int
    latitude: float
    longitude: float
    damage_type: str
    priority_level: str
    priority_score: float
    status: str
    confidence: float
    detected_at: datetime
    thumbnail_url: str | None


class MapIncidentsResponse(BaseModel):
    items: list[MapIncident]
    total_with_gps: int
    total_without_gps: int
    truncated: bool


def _grouped_counts(db: Session, column, conditions) -> dict[str, int]:  # noqa: ANN001
    rows = db.execute(
        select(column, func.count(Detection.id)).where(*conditions).group_by(column)
    ).all()
    return {str(k): int(v) for k, v in rows if k is not None}


def _detection_items(
    db: Session, conditions, sort_by: str, limit: int  # noqa: ANN001
) -> list[DetectionListItemResponse]:
    rows = (
        db.execute(apply_sort(select(Detection).where(*conditions), sort_by, "desc").limit(limit))
        .scalars()
        .all()
    )
    evidence, history = load_related(db, [d.id for d in rows])
    return [serialize_detection_item(d, evidence.get(d.id), history.get(d.id)) for d in rows]


@dashboard_router.get("/summary", response_model=DashboardSummaryResponse)
def get_dashboard_summary(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
) -> DashboardSummaryResponse:
    """Return KPI counts, distributions, and recent/critical lists for the given filters."""
    conditions = build_conditions(current_user, filters)
    total = int(db.execute(select(func.count(Detection.id)).where(*conditions)).scalar_one())
    by_status = _grouped_counts(db, Detection.status, conditions)
    with_gps = int(
        db.execute(
            select(func.count(Detection.id)).where(
                *conditions, Detection.latitude.is_not(None), Detection.longitude.is_not(None)
            )
        ).scalar_one()
    )
    avg_conf = db.execute(select(func.avg(Detection.confidence)).where(*conditions)).scalar_one()

    valid_total = total - by_status.get(DetectionStatus.INVALID.value, 0)
    completed = by_status.get(DetectionStatus.COMPLETED.value, 0)
    critical_conditions = [
        *conditions,
        Detection.priority_level == PriorityLevel.CRITICAL.value,
        Detection.status.in_(_OPEN_STATUSES),
    ]
    critical_open = int(
        db.execute(select(func.count(Detection.id)).where(*critical_conditions)).scalar_one()
    )

    return DashboardSummaryResponse(
        total=total,
        critical_open=critical_open,
        by_status=by_status,
        by_damage_type=_grouped_counts(db, Detection.damage_type, conditions),
        by_priority_level=_grouped_counts(db, Detection.priority_level, conditions),
        completion_rate=round(completed / valid_total, 4) if valid_total > 0 else None,
        with_gps=with_gps,
        without_gps=total - with_gps,
        avg_confidence=round(float(avg_conf), 4) if avg_conf is not None else None,
        demo_count=int(
            db.execute(
                select(func.count(Detection.id)).where(
                    *conditions, Detection.source_type == "DEMO"
                )
            ).scalar_one()
        ),
        recent=_detection_items(db, conditions, "detected_at", 5),
        critical=_detection_items(db, critical_conditions, "priority_score", 5),
    )


@dashboard_router.get("/trends", response_model=TrendsResponse)
def get_dashboard_trends(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
    bucket: Annotated[Literal["day", "week", "month"], Query()] = "day",
) -> TrendsResponse:
    """Return detection counts per local-time bucket split by damage type."""
    conditions = build_conditions(current_user, filters)
    bucket_expr = func.date_trunc(
        bucket, func.timezone(DISPLAY_TIMEZONE, Detection.detected_at)
    ).label("bucket_start")
    rows = db.execute(
        select(bucket_expr, Detection.damage_type, func.count(Detection.id))
        .where(*conditions)
        .group_by(bucket_expr, Detection.damage_type)
        .order_by(bucket_expr)
    ).all()

    points: dict[str, TrendPoint] = {}
    for bucket_start, damage_type, count in rows:
        key = bucket_start.date().isoformat()
        point = points.setdefault(key, TrendPoint(bucket_start=key, total=0, by_damage_type={}))
        point.total += int(count)
        point.by_damage_type[str(damage_type)] = int(count)
    return TrendsResponse(bucket=bucket, timezone=DISPLAY_TIMEZONE, points=list(points.values()))


@map_router.get("/incidents", response_model=MapIncidentsResponse)
def get_map_incidents(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    filters: Annotated[DetectionFilters, Depends(get_filters)],
) -> MapIncidentsResponse:
    """Return only detections with real GPS coordinates; never fabricate locations."""
    conditions = build_conditions(current_user, filters)
    gps_cond = and_(Detection.latitude.is_not(None), Detection.longitude.is_not(None))
    total_with_gps = int(
        db.execute(select(func.count(Detection.id)).where(*conditions, gps_cond)).scalar_one()
    )
    total_all = int(db.execute(select(func.count(Detection.id)).where(*conditions)).scalar_one())
    rows = db.execute(
        select(Detection, Evidence.id)
        .outerjoin(Evidence, Evidence.detection_id == Detection.id)
        .where(*conditions, gps_cond)
        .order_by(Detection.priority_score.desc(), Detection.id.desc())
        .limit(MAP_MAX_MARKERS)
    ).all()
    items = [
        MapIncident(
            id=d.id,
            latitude=float(d.latitude),
            longitude=float(d.longitude),
            damage_type=d.damage_type,
            priority_level=d.priority_level,
            priority_score=d.priority_score,
            status=d.status,
            confidence=d.confidence,
            detected_at=d.detected_at,
            thumbnail_url=f"/api/v1/evidence/{ev_id}/thumbnail" if ev_id else None,
        )
        for d, ev_id in rows
    ]
    return MapIncidentsResponse(
        items=items,
        total_with_gps=total_with_gps,
        total_without_gps=total_all - total_with_gps,
        truncated=total_with_gps > len(items),
    )
