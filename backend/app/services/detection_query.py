"""Shared, role-scoped detection filtering used by list, export, dashboard, and map endpoints."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, Select, and_, cast, or_, select
from sqlalchemy.types import String

from app.models.analysis_session import AnalysisSession
from app.models.detection import Detection
from app.models.enums import UserRole
from app.models.user import User


@dataclass(frozen=True)
class DetectionFilters:
    """Optional filters applied on top of the caller's access scope."""

    damage_type: str | None = None
    priority_level: str | None = None
    status: str | None = None
    source_type: str | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    min_confidence: float | None = None
    has_gps: bool | None = None
    session_id: int | None = None
    search: str | None = None


def scope_condition(user: User) -> ColumnElement[bool] | None:
    """Return the row-level access condition: ADMIN sees all, OPERATOR only own sessions."""
    if user.role == UserRole.ADMIN.value:
        return None
    owned_sessions = select(AnalysisSession.id).where(AnalysisSession.started_by == user.id)
    return Detection.session_id.in_(owned_sessions)


def _escape_like(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def build_conditions(user: User, filters: DetectionFilters) -> list[ColumnElement[bool]]:
    """Translate access scope + filters into SQLAlchemy WHERE conditions."""
    conditions: list[ColumnElement[bool]] = []
    scope = scope_condition(user)
    if scope is not None:
        conditions.append(scope)
    if filters.damage_type:
        conditions.append(Detection.damage_type == filters.damage_type)
    if filters.priority_level:
        conditions.append(Detection.priority_level == filters.priority_level)
    if filters.status:
        conditions.append(Detection.status == filters.status)
    if filters.source_type:
        conditions.append(Detection.source_type == filters.source_type)
    if filters.date_from is not None:
        conditions.append(Detection.detected_at >= filters.date_from)
    if filters.date_to is not None:
        conditions.append(Detection.detected_at <= filters.date_to)
    if filters.min_confidence is not None:
        conditions.append(Detection.confidence >= filters.min_confidence)
    if filters.session_id is not None:
        conditions.append(Detection.session_id == filters.session_id)
    if filters.has_gps is True:
        conditions.append(and_(Detection.latitude.is_not(None), Detection.longitude.is_not(None)))
    elif filters.has_gps is False:
        conditions.append(or_(Detection.latitude.is_(None), Detection.longitude.is_(None)))
    if filters.search and filters.search.strip():
        term = f"%{_escape_like(filters.search.strip())}%"
        conditions.append(
            or_(
                Detection.source_name.ilike(term, escape="\\"),
                Detection.event_key.ilike(term, escape="\\"),
                cast(Detection.id, String).ilike(term, escape="\\"),
            )
        )
    return conditions


SORT_COLUMNS: dict[str, Any] = {
    "detected_at": Detection.detected_at,
    "priority_score": Detection.priority_score,
    "confidence": Detection.confidence,
    "id": Detection.id,
}


def apply_sort(query: Select[Any], sort_by: str, sort_dir: str) -> Select[Any]:
    """Apply a whitelisted sort column with a stable id tiebreaker."""
    column = SORT_COLUMNS.get(sort_by, Detection.detected_at)
    ordered = column.asc() if sort_dir == "asc" else column.desc()
    tiebreak = Detection.id.asc() if sort_dir == "asc" else Detection.id.desc()
    return query.order_by(ordered, tiebreak)
