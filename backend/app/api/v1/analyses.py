"""Analysis upload, history, progress polling, cancellation, and results endpoints."""

import re
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_analysis_service, get_current_user, get_db, get_settings_dep
from app.core.config import Settings
from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.detection import Detection
from app.models.detection_status_history import DetectionStatusHistory
from app.models.enums import DamageType, PriorityLevel, SessionStatus, SourceType
from app.models.evidence import Evidence
from app.models.user import User
from app.schemas.analysis import (
    AnalysisCreateResponse,
    AnalysisListResponse,
    AnalysisResultsResponse,
    AnalysisSessionResponse,
    DetectionBBoxResponse,
    DetectionListItemResponse,
    EvidenceLinksResponse,
    LiveSessionCreateRequest,
    LiveStatusResponse,
    RecordingListResponse,
    RecordingPartResponse,
    StatusHistoryItemResponse,
)
from app.services import live_recording
from app.services.analysis_service import AnalysisService
from app.services.live_frames import LiveFrameStore

router = APIRouter()

_CANCELLABLE_STATES = frozenset(
    {
        SessionStatus.PENDING.value,
        SessionStatus.QUEUED.value,
        SessionStatus.PROCESSING.value,
    }
)
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s]+")
_POSIX_ABS_PATH_RE = re.compile(r"/(?:var|home|app|opt|tmp|etc|mnt|usr)/[^\s]+")


def sanitize_error_message(raw_message: str | None) -> str | None:
    """Strip internal filesystem paths while preserving safe diagnostic context."""
    if not raw_message:
        return None
    cleaned = _WINDOWS_PATH_RE.sub("[dahili-yol]", raw_message)
    cleaned = _POSIX_ABS_PATH_RE.sub("[dahili-yol]", cleaned)
    return cleaned[:400]


def compute_progress_percent(session: AnalysisSession) -> float | None:
    """Compute progress strictly from measured counts; return None when total_frames is unknown."""
    if session.status == SessionStatus.COMPLETED.value:
        return 100.0
    if session.total_frames is not None and session.total_frames > 0:
        return round(min(99.0, (session.frames_processed / session.total_frames) * 100.0), 2)
    return None


def serialize_session(session: AnalysisSession, *, detection_count: int) -> AnalysisSessionResponse:
    """Map an AnalysisSession ORM row into a safe API response without internal paths."""
    return AnalysisSessionResponse(
        id=session.id,
        source_type=session.source_type,
        source_name=session.source_name,
        status=session.status,
        confidence_threshold=session.confidence_threshold,
        frames_processed=session.frames_processed,
        total_frames=session.total_frames,
        progress_percent=compute_progress_percent(session),
        avg_fps=session.avg_fps,
        avg_latency_ms=session.avg_latency_ms,
        detection_count=detection_count,
        cancellable=session.status in _CANCELLABLE_STATES,
        cancel_requested=session.cancel_requested,
        pause_requested=session.pause_requested,
        realtime_replay=session.realtime_replay,
        error_message=sanitize_error_message(session.error_message),
        created_at=session.created_at,
        started_at=session.started_at,
        ended_at=session.ended_at,
        latitude=session.latitude,
        longitude=session.longitude,
        location_source=session.location_source,
    )


def build_evidence_links(evidence: Evidence | None) -> EvidenceLinksResponse | None:
    """Return authorized API URLs for stored evidence variants (never raw disk paths)."""
    if evidence is None:
        return None
    return EvidenceLinksResponse(
        id=evidence.id,
        original_url=f"/api/v1/evidence/{evidence.id}/original",
        annotated_url=f"/api/v1/evidence/{evidence.id}/annotated",
        thumbnail_url=f"/api/v1/evidence/{evidence.id}/thumbnail",
    )


def serialize_history_item(item: DetectionStatusHistory | None) -> StatusHistoryItemResponse | None:
    if item is None:
        return None
    return StatusHistoryItemResponse(
        id=item.id,
        entry_type=item.entry_type,
        old_status=item.old_status,
        new_status=item.new_status,
        changed_by=item.changed_by,
        description=item.description,
        changed_at=item.changed_at,
    )


def serialize_detection_item(
    detection: Detection,
    evidence: Evidence | None,
    latest_history: DetectionStatusHistory | None = None,
) -> DetectionListItemResponse:
    return DetectionListItemResponse(
        id=detection.id,
        event_key=detection.event_key,
        session_id=detection.session_id,
        track_id=detection.track_id,
        damage_type=detection.damage_type,
        raw_class_name=detection.raw_class_name,
        confidence=detection.confidence,
        priority_score=detection.priority_score,
        priority_level=detection.priority_level,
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
        latest_history=serialize_history_item(latest_history),
        latitude=detection.latitude,
        longitude=detection.longitude,
    )


def _count_detections_by_session(db: Session, session_ids: list[int]) -> dict[int, int]:
    if not session_ids:
        return {}
    rows = db.execute(
        select(Detection.session_id, func.count(Detection.id))
        .where(Detection.session_id.in_(session_ids))
        .group_by(Detection.session_id)
    ).all()
    return {int(sid): int(cnt) for sid, cnt in rows if sid is not None}


@router.post(
    "",
    response_model=AnalysisCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_analysis(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    file: Annotated[UploadFile, File(...)],
    source_type: Annotated[Literal["IMAGE", "VIDEO", "DEMO"], Form(...)],
    confidence_threshold: Annotated[float, Form()] = 0.35,
    latitude: Annotated[float | None, Form(ge=-90.0, le=90.0)] = None,
    longitude: Annotated[float | None, Form(ge=-180.0, le=180.0)] = None,
    gps_track: Annotated[UploadFile | None, File()] = None,
    video_started_at: Annotated[datetime | None, Form()] = None,
    realtime_replay: Annotated[bool, Form()] = False,
) -> AnalysisCreateResponse:
    """Validate an uploaded image/video, store it securely, and enqueue analysis."""
    gps_bytes: bytes | None = None
    if gps_track is not None:
        try:
            gps_bytes = gps_track.file.read(5 * 1024 * 1024 + 1)
        finally:
            gps_track.file.close()
    try:
        session = analysis_service.create_analysis(
            db,
            user=current_user,
            file_stream=file.file,
            original_filename=file.filename or "upload",
            source_type=SourceType(source_type),
            confidence_threshold=confidence_threshold,
            content_type=file.content_type,
            latitude=latitude,
            longitude=longitude,
            gps_track_bytes=gps_bytes,
            video_started_at=video_started_at,
            realtime_replay=realtime_replay,
        )
    finally:
        file.file.close()

    return AnalysisCreateResponse(
        session_id=session.id,
        source_type=session.source_type,
        source_name=session.source_name,
        status=session.status,
        confidence_threshold=session.confidence_threshold,
        total_frames=session.total_frames,
        created_at=session.created_at,
    )


@router.post(
    "/live",
    response_model=AnalysisSessionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_live_session(
    payload: LiveSessionCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
) -> AnalysisSessionResponse:
    """Queue a live camera session on the vision worker host."""
    session = analysis_service.create_live_session(
        db,
        user=current_user,
        camera_index=payload.camera_index,
        confidence_threshold=payload.confidence_threshold,
        latitude=payload.latitude,
        longitude=payload.longitude,
        stream_url=payload.stream_url,
    )
    return serialize_session(session, detection_count=0)


@router.get("", response_model=AnalysisListResponse)
def list_analyses(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    status_filter: Annotated[SessionStatus | None, Query(alias="status")] = None,
    source_type: Annotated[SourceType | None, Query()] = None,
    created_from: Annotated[datetime | None, Query()] = None,
    created_to: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AnalysisListResponse:
    """List analysis sessions scoped to owner (OPERATOR) or all users (ADMIN)."""
    if created_from and created_to and created_from > created_to:
        raise AppError(
            status_code=422,
            code="INVALID_DATE_RANGE",
            message="Başlangıç tarihi bitiş tarihinden sonra olamaz.",
        )

    sessions, total = analysis_service.list_analyses(
        db,
        requesting_user=current_user,
        status=status_filter,
        source_type=source_type,
        created_from=created_from,
        created_to=created_to,
        limit=limit,
        offset=offset,
    )
    counts = _count_detections_by_session(db, [s.id for s in sessions])
    return AnalysisListResponse(
        items=[serialize_session(s, detection_count=counts.get(s.id, 0)) for s in sessions],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{session_id}", response_model=AnalysisSessionResponse)
def get_analysis(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
) -> AnalysisSessionResponse:
    """Fetch status, progress, and runtime metrics for a single authorized analysis session."""
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)
    counts = _count_detections_by_session(db, [session.id])
    return serialize_session(session, detection_count=counts.get(session.id, 0))


@router.post("/{session_id}/cancel", response_model=AnalysisSessionResponse)
def cancel_analysis(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
) -> AnalysisSessionResponse:
    """Cancel a queued analysis immediately or request cooperative worker shutdown."""
    session = analysis_service.request_cancel(db, session_id, requesting_user=current_user)
    counts = _count_detections_by_session(db, [session.id])
    return serialize_session(session, detection_count=counts.get(session.id, 0))


@router.get("/{session_id}/results", response_model=AnalysisResultsResponse)
def get_analysis_results(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    damage_type: Annotated[DamageType | None, Query()] = None,
    priority_level: Annotated[PriorityLevel | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AnalysisResultsResponse:
    """Return authorized detections, evidence links, and aggregate counts for `session_id`."""
    _ = settings
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)

    base_conditions = [Detection.session_id == session.id]
    filtered_conditions = list(base_conditions)
    if damage_type is not None:
        filtered_conditions.append(Detection.damage_type == damage_type.value)
    if priority_level is not None:
        filtered_conditions.append(Detection.priority_level == priority_level.value)

    total_session_detections = int(
        db.execute(select(func.count(Detection.id)).where(*base_conditions)).scalar_one()
    )
    filtered_total = int(
        db.execute(select(func.count(Detection.id)).where(*filtered_conditions)).scalar_one()
    )

    dmg_rows = db.execute(
        select(Detection.damage_type, func.count(Detection.id))
        .where(*base_conditions)
        .group_by(Detection.damage_type)
    ).all()
    prio_rows = db.execute(
        select(Detection.priority_level, func.count(Detection.id))
        .where(*base_conditions)
        .group_by(Detection.priority_level)
    ).all()

    detections = (
        db.execute(
            select(Detection)
            .where(*filtered_conditions)
            .order_by(Detection.priority_score.desc(), Detection.id.asc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )

    det_ids = [d.id for d in detections]
    evidence_by_det: dict[int, Evidence] = {}
    history_by_det: dict[int, DetectionStatusHistory] = {}
    if det_ids:
        ev_rows = (
            db.execute(select(Evidence).where(Evidence.detection_id.in_(det_ids))).scalars().all()
        )
        evidence_by_det = {ev.detection_id: ev for ev in ev_rows}

        hist_rows = (
            db.execute(
                select(DetectionStatusHistory)
                .where(DetectionStatusHistory.detection_id.in_(det_ids))
                .order_by(
                    DetectionStatusHistory.changed_at.desc(),
                    DetectionStatusHistory.id.desc(),
                )
            )
            .scalars()
            .all()
        )
        for hist in hist_rows:
            history_by_det.setdefault(hist.detection_id, hist)

    return AnalysisResultsResponse(
        session=serialize_session(session, detection_count=total_session_detections),
        items=[
            serialize_detection_item(
                det,
                evidence_by_det.get(det.id),
                history_by_det.get(det.id),
            )
            for det in detections
        ],
        total=filtered_total,
        limit=limit,
        offset=offset,
        by_damage_type={str(k): int(v) for k, v in dmg_rows},
        by_priority_level={str(k): int(v) for k, v in prio_rows},
    )


def get_live_store(
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> LiveFrameStore:
    return LiveFrameStore(settings.resolved_storage_root)


@router.post("/{session_id}/pause", response_model=AnalysisSessionResponse)
def pause_analysis(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
) -> AnalysisSessionResponse:
    """Ask the worker to pause frame processing for a camera/video session."""
    session = analysis_service.set_paused(db, session_id, requesting_user=current_user, paused=True)
    return serialize_session(
        session, detection_count=_count_detections_by_session(db, [session.id]).get(session.id, 0)
    )


@router.post("/{session_id}/resume", response_model=AnalysisSessionResponse)
def resume_analysis(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
) -> AnalysisSessionResponse:
    """Resume a paused camera/video session."""
    session = analysis_service.set_paused(
        db, session_id, requesting_user=current_user, paused=False
    )
    return serialize_session(
        session, detection_count=_count_detections_by_session(db, [session.id]).get(session.id, 0)
    )


@router.get("/{session_id}/recordings", response_model=RecordingListResponse)
def list_recordings(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> RecordingListResponse:
    """Completed MP4 segments of a live camera session (annotated view, in order)."""
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)
    parts = live_recording.list_parts(settings.resolved_storage_root, session.id)
    return RecordingListResponse(
        session_id=session.id,
        parts=[
            RecordingPartResponse(
                name=p.name,
                size_bytes=p.size_bytes,
                url=f"/api/v1/analyses/{session.id}/recordings/{p.name}",
            )
            for p in parts
        ],
    )


@router.get("/{session_id}/recordings/{name}")
def get_recording(
    session_id: int,
    name: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> FileResponse:
    """Serve one recorded segment (supports range requests, so it can be seeked in a player)."""
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)
    path = live_recording.resolve_part(settings.resolved_storage_root, session.id, name)
    if path is None:
        raise AppError(status_code=404, code="RECORDING_NOT_FOUND", message="Kayıt bulunamadı.")
    return FileResponse(path, media_type="video/mp4", filename=name)


@router.get("/{session_id}/live", response_model=LiveStatusResponse)
def get_live_status(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    live_store: Annotated[LiveFrameStore, Depends(get_live_store)],
) -> LiveStatusResponse:
    """Return measured live metrics published by the worker for an active session."""
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)
    detection_count = _count_detections_by_session(db, [session.id]).get(session.id, 0)
    meta = (
        live_store.read_meta(session.id)
        if session.status == SessionStatus.PROCESSING.value
        else None
    )
    base = serialize_session(session, detection_count=detection_count)
    if not meta:
        return LiveStatusResponse(session=base, streaming=False, paused=session.pause_requested)
    allowed = set(LiveStatusResponse.model_fields) - {"session", "streaming"}
    return LiveStatusResponse(
        session=base,
        streaming=True,
        **{k: v for k, v in meta.items() if k in allowed},
    )


_MJPEG_BOUNDARY = "roadguardframe"
_STREAM_POLL_SECONDS = 0.04
_STREAM_STATUS_CHECK_SECONDS = 2.0
_STREAM_IDLE_TIMEOUT_SECONDS = 30.0


@router.get("/{session_id}/stream.mjpg")
def stream_analysis_frames(
    request: Request,
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    analysis_service: Annotated[AnalysisService, Depends(get_analysis_service)],
    live_store: Annotated[LiveFrameStore, Depends(get_live_store)],
) -> StreamingResponse:
    """Stream the worker's real annotated frames as MJPEG until the session ends."""
    session = analysis_service.get_analysis(db, session_id, requesting_user=current_user)
    if session.status not in {SessionStatus.QUEUED.value, SessionStatus.PROCESSING.value}:
        raise AppError(
            status_code=409,
            code="ANALYSIS_NOT_LIVE",
            message="Bu analiz için canlı görüntü akışı yok.",
        )
    target_id = session.id
    session_factory = request.app.state.session_factory
    db.close()

    def _frames() -> Iterator[bytes]:
        last_mtime = -1
        last_frame_ts = time.monotonic()
        last_status_ts = 0.0
        while True:
            now = time.monotonic()
            if now - last_status_ts >= _STREAM_STATUS_CHECK_SECONDS:
                last_status_ts = now
                with session_factory() as check_db:
                    current = check_db.execute(
                        select(AnalysisSession.status).where(AnalysisSession.id == target_id)
                    ).scalar_one_or_none()
                if current not in {SessionStatus.QUEUED.value, SessionStatus.PROCESSING.value}:
                    return
            if now - last_frame_ts > _STREAM_IDLE_TIMEOUT_SECONDS:
                return
            frame = live_store.read_frame(target_id)
            if frame is not None and frame[0] != last_mtime:
                last_mtime, payload = frame
                last_frame_ts = now
                yield (
                    (
                        f"--{_MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(payload)}\r\n\r\n"
                    ).encode("ascii")
                    + payload
                    + b"\r\n"
                )
            time.sleep(_STREAM_POLL_SECONDS)

    return StreamingResponse(
        _frames(),
        media_type=f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}",
        headers={"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"},
    )
