"""Detection detail endpoint with priority breakdown and status history."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.api.v1.analyses import (
    build_evidence_links,
    serialize_history_item,
    serialize_session,
)
from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.detection import Detection
from app.models.detection_status_history import DetectionStatusHistory
from app.models.enums import UserRole
from app.models.evidence import Evidence
from app.models.user import User
from app.schemas.analysis import (
    DetectionBBoxResponse,
    DetectionDetailResponse,
    StatusHistoryItemResponse,
)

router = APIRouter()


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


@router.get("/{detection_id}", response_model=DetectionDetailResponse)
def get_detection_detail(
    detection_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DetectionDetailResponse:
    """Return detection metadata, priority breakdown, evidence URLs, and status history."""
    detection = db.get(Detection, detection_id)
    if detection is None:
        raise AppError(
            status_code=404,
            code="DETECTION_NOT_FOUND",
            message="Tespit kaydı bulunamadı.",
        )

    session = ensure_detection_access(db, detection, current_user)
    evidence = db.execute(
        select(Evidence).where(Evidence.detection_id == detection.id)
    ).scalar_one_or_none()
    history_rows = (
        db.execute(
            select(DetectionStatusHistory)
            .where(DetectionStatusHistory.detection_id == detection.id)
            .order_by(DetectionStatusHistory.changed_at.asc(), DetectionStatusHistory.id.asc())
        )
        .scalars()
        .all()
    )

    session_response = None
    if session is not None:
        det_count = int(
            db.execute(
                select(func.count(Detection.id)).where(Detection.session_id == session.id)
            ).scalar_one()
        )
        session_response = serialize_session(session, detection_count=det_count)

    history_items: list[StatusHistoryItemResponse] = [
        item for item in (serialize_history_item(h) for h in history_rows) if item is not None
    ]

    return DetectionDetailResponse(
        id=detection.id,
        event_key=detection.event_key,
        session_id=detection.session_id,
        track_id=detection.track_id,
        damage_type=detection.damage_type,
        raw_class_name=detection.raw_class_name,
        confidence=detection.confidence,
        priority_score=detection.priority_score,
        priority_level=detection.priority_level,
        priority_breakdown=detection.priority_breakdown,
        bbox=DetectionBBoxResponse(
            x=detection.bbox_x,
            y=detection.bbox_y,
            width=detection.bbox_width,
            height=detection.bbox_height,
        ),
        frame_width=detection.frame_width,
        frame_height=detection.frame_height,
        video_position_ms=detection.video_position_ms,
        detected_at=detection.detected_at,
        source_type=detection.source_type,
        source_name=detection.source_name,
        status=detection.status,
        evidence=build_evidence_links(evidence),
        latest_history=history_items[-1] if history_items else None,
        session=session_response,
        status_history=history_items,
    )
