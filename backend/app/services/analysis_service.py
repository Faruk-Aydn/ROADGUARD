"""Application service orchestrating analysis session creation, access, and cancellation."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import BinaryIO

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.enums import SessionStatus, SourceType, UserRole
from app.models.user import User
from app.services.geo import extract_exif_gps, validate_coordinate_pair
from app.services.gps_track import build_track, parse_gpx
from app.services.job_queue import JobQueueService
from app.services.storage_service import IMAGE_EXTENSIONS, StorageService
from app.services.stream_url import STREAM_PREFIX, validate_stream_url


def is_image_filename(filename: str) -> bool:
    """True when the upload name has an accepted still-image extension."""
    suffix = filename.replace("\\", "/").rsplit("/", 1)[-1].rpartition(".")[2].lower()
    return f".{suffix}" in IMAGE_EXTENSIONS


_ACTIVE_USER_JOB_STATUSES = (
    SessionStatus.PENDING.value,
    SessionStatus.QUEUED.value,
    SessionStatus.PROCESSING.value,
)
_CANCELLABLE_STATUSES = frozenset(
    {
        SessionStatus.PENDING.value,
        SessionStatus.QUEUED.value,
        SessionStatus.PROCESSING.value,
    }
)


@dataclass(frozen=True, slots=True)
class AnalysisProgress:
    """Computed progress and measured runtime metrics for an analysis session."""

    session_id: int
    status: str
    frames_processed: int
    total_frames: int | None
    progress_percent: float
    cancel_requested: bool
    avg_fps: float | None
    avg_latency_ms: float | None
    error_message: str | None


class AnalysisService:
    """Coordinates upload persistence, queue enrollment, ownership checks, and cancellation."""

    def __init__(
        self,
        storage_service: StorageService,
        job_queue: JobQueueService,
        *,
        max_pending_jobs_per_user: int = 5,
        default_max_attempts: int = 3,
    ) -> None:
        if max_pending_jobs_per_user < 1:
            raise ValueError("max_pending_jobs_per_user must be >= 1.")
        if default_max_attempts < 1:
            raise ValueError("default_max_attempts must be >= 1.")

        self._storage = storage_service
        self._queue = job_queue
        self._max_pending_jobs_per_user = max_pending_jobs_per_user
        self._default_max_attempts = default_max_attempts

    def create_analysis(
        self,
        db: Session,
        *,
        user: User,
        file_stream: BinaryIO,
        original_filename: str,
        source_type: SourceType | str,
        confidence_threshold: float = 0.35,
        model_version_id: int | None = None,
        content_type: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        gps_track_bytes: bytes | None = None,
        video_started_at: datetime | None = None,
        realtime_replay: bool = False,
    ) -> AnalysisSession:
        """Create an AnalysisSession, store validated media, and enqueue it atomically."""
        try:
            kind = SourceType(source_type)
        except ValueError as exc:
            raise AppError(
                status_code=400,
                code="UNSUPPORTED_SOURCE_TYPE",
                message=f"Geçersiz kaynak türü: {source_type}.",
            ) from exc

        if kind not in {SourceType.IMAGE, SourceType.VIDEO, SourceType.DEMO}:
            raise AppError(
                status_code=400,
                code="UNSUPPORTED_SOURCE_TYPE",
                message="Yalnızca IMAGE, VIDEO veya DEMO analizleri kuyruğa alınabilir.",
            )
        # DEMO is an image or video explicitly labeled as sample/presentation material.
        storage_kind = kind
        if kind == SourceType.DEMO:
            storage_kind = (
                SourceType.IMAGE if is_image_filename(original_filename) else SourceType.VIDEO
            )

        if not (0.0 < confidence_threshold <= 1.0):
            raise AppError(
                status_code=422,
                code="INVALID_CONFIDENCE_THRESHOLD",
                message="Güven eşiği 0.0 ile 1.0 arasında olmalıdır.",
            )

        if realtime_replay and storage_kind != SourceType.VIDEO:
            raise AppError(
                status_code=422,
                code="REPLAY_ONLY_FOR_VIDEO",
                message="Gerçek zamanlı oynatma yalnızca video analizlerinde kullanılabilir.",
            )

        manual_location = validate_coordinate_pair(latitude, longitude)
        track = None
        if gps_track_bytes:
            if storage_kind == SourceType.IMAGE:
                raise AppError(
                    status_code=422,
                    code="GPX_NOT_FOR_IMAGES",
                    message="GPX izi yalnızca video analizleriyle kullanılabilir.",
                )
            track = build_track(parse_gpx(gps_track_bytes), video_started_at)

        active_count = db.execute(
            select(func.count(AnalysisSession.id)).where(
                AnalysisSession.started_by == user.id,
                AnalysisSession.status.in_(_ACTIVE_USER_JOB_STATUSES),
            )
        ).scalar_one()
        if active_count >= self._max_pending_jobs_per_user:
            raise AppError(
                status_code=429,
                code="TOO_MANY_PENDING_ANALYSES",
                message="Aynı anda izin verilen maksimum bekleyen analiz sayısına ulaşıldı.",
            )

        session = AnalysisSession(
            source_type=kind.value,
            source_name=original_filename[:255] or "upload",
            model_version_id=model_version_id,
            confidence_threshold=confidence_threshold,
            status=SessionStatus.PENDING.value,
            total_frames=1 if storage_kind == SourceType.IMAGE else None,
            # A replay saves events while it plays and drops different frames each time, so a
            # second run cannot be merged with the first: like a camera, it is never re-run.
            max_attempts=1 if realtime_replay else self._default_max_attempts,
            started_by=user.id,
            realtime_replay=realtime_replay,
        )
        if track is not None:
            first = next((p for p in track if p[0] >= 0), track[-1])
            session.gps_track = [[round(t, 3), lat, lon] for t, lat, lon in track]
            session.latitude, session.longitude = first[1], first[2]
            session.location_source = "GPX"
        elif manual_location is not None:
            session.latitude, session.longitude = manual_location
            session.location_source = "MANUAL"
        db.add(session)
        db.flush()

        stored = None
        try:
            stored = self._storage.store_upload(
                file_stream,
                original_filename=original_filename,
                source_type=storage_kind,
                user_id=user.id,
                session_id=session.id,
                content_type=content_type,
            )
            session.source_name = stored.safe_display_name
            session.input_file_path = stored.relative_path
            session.input_sha256 = stored.sha256
            if manual_location is None and storage_kind == SourceType.IMAGE:
                exif_location = extract_exif_gps(
                    self._storage.resolve_relative_path(stored.relative_path)
                )
                if exif_location is not None:
                    session.latitude, session.longitude = exif_location
                    session.location_source = "EXIF"
            self._queue.enqueue(db, session, commit=False)
            db.commit()
            db.refresh(session)
            return session
        except Exception:
            db.rollback()
            if stored is not None:
                self._storage.delete_file(stored.relative_path)
            raise

    def create_live_session(
        self,
        db: Session,
        *,
        user: User,
        camera_index: int = 0,
        confidence_threshold: float = 0.35,
        latitude: float | None = None,
        longitude: float | None = None,
        stream_url: str | None = None,
    ) -> AnalysisSession:
        """Queue a live CAMERA session; only one camera session may be active system-wide."""
        if not (0 <= camera_index <= 16):
            raise AppError(
                status_code=422,
                code="INVALID_CAMERA_INDEX",
                message="Kamera indeksi 0 ile 16 arasında olmalıdır.",
            )
        if not (0.0 < confidence_threshold <= 1.0):
            raise AppError(
                status_code=422,
                code="INVALID_CONFIDENCE_THRESHOLD",
                message="Güven eşiği 0.0 ile 1.0 arasında olmalıdır.",
            )
        location = validate_coordinate_pair(latitude, longitude)
        source_name = (
            f"{STREAM_PREFIX}{validate_stream_url(stream_url)}"
            if stream_url
            else f"camera:{camera_index}"
        )

        active_camera = db.execute(
            select(AnalysisSession.id)
            .where(
                AnalysisSession.source_type == SourceType.CAMERA.value,
                AnalysisSession.status.in_(_ACTIVE_USER_JOB_STATUSES),
            )
            .with_for_update()
        ).first()
        if active_camera is not None:
            raise AppError(
                status_code=409,
                code="CAMERA_SESSION_ACTIVE",
                message="Zaten aktif bir kamera oturumu var. Önce onu durdurun.",
                details={"session_id": int(active_camera[0])},
            )

        session = AnalysisSession(
            source_type=SourceType.CAMERA.value,
            source_name=source_name,
            confidence_threshold=confidence_threshold,
            status=SessionStatus.PENDING.value,
            total_frames=None,
            max_attempts=1,
            started_by=user.id,
        )
        if location is not None:
            session.latitude, session.longitude = location
            session.location_source = "MANUAL"
        db.add(session)
        db.flush()
        self._queue.enqueue(db, session, commit=False)
        db.commit()
        db.refresh(session)
        return session

    def set_paused(
        self,
        db: Session,
        session_id: int,
        *,
        requesting_user: User,
        paused: bool,
    ) -> AnalysisSession:
        """Request the worker to pause or resume an actively processing camera/video session."""
        self.get_analysis(db, session_id, requesting_user=requesting_user)
        session = db.execute(
            select(AnalysisSession).where(AnalysisSession.id == session_id).with_for_update()
        ).scalar_one()
        if session.source_type == SourceType.IMAGE.value or (
            session.source_type == SourceType.DEMO.value
            and is_image_filename(session.input_file_path or "")
        ):
            db.rollback()
            raise AppError(
                status_code=409,
                code="ANALYSIS_NOT_PAUSABLE",
                message="Tekil görsel analizleri duraklatılamaz.",
            )
        if session.status not in {SessionStatus.QUEUED.value, SessionStatus.PROCESSING.value}:
            db.rollback()
            raise AppError(
                status_code=409,
                code="ANALYSIS_NOT_PAUSABLE",
                message=f"'{session.status}' durumundaki analiz duraklatılamaz.",
            )
        session.pause_requested = paused
        db.commit()
        db.refresh(session)
        return session

    def get_analysis(
        self,
        db: Session,
        session_id: int,
        *,
        requesting_user: User,
    ) -> AnalysisSession:
        """Fetch an AnalysisSession while enforcing ADMIN or owner-only access."""
        session = db.get(AnalysisSession, session_id)
        if session is None:
            raise AppError(
                status_code=404,
                code="ANALYSIS_NOT_FOUND",
                message="Analiz oturumu bulunamadı.",
            )

        if (
            requesting_user.role != UserRole.ADMIN.value
            and session.started_by != requesting_user.id
        ):
            raise AppError(
                status_code=403,
                code="FORBIDDEN",
                message="Bu analiz oturumuna erişim yetkiniz bulunmuyor.",
            )
        return session

    def list_analyses(
        self,
        db: Session,
        *,
        requesting_user: User,
        status: SessionStatus | str | None = None,
        source_type: SourceType | str | None = None,
        created_from: datetime | None = None,
        created_to: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AnalysisSession], int]:
        """List analyses visible to `requesting_user` with total count."""
        conditions = []
        if requesting_user.role != UserRole.ADMIN.value:
            conditions.append(AnalysisSession.started_by == requesting_user.id)
        if status is not None:
            conditions.append(AnalysisSession.status == SessionStatus(status).value)
        if source_type is not None:
            conditions.append(AnalysisSession.source_type == SourceType(source_type).value)
        if created_from is not None:
            conditions.append(AnalysisSession.created_at >= created_from)
        if created_to is not None:
            conditions.append(AnalysisSession.created_at <= created_to)

        total = db.execute(select(func.count(AnalysisSession.id)).where(*conditions)).scalar_one()
        items = (
            db.execute(
                select(AnalysisSession)
                .where(*conditions)
                .order_by(AnalysisSession.created_at.desc(), AnalysisSession.id.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        return list(items), int(total)

    def get_progress(
        self,
        db: Session,
        session_id: int,
        *,
        requesting_user: User,
    ) -> AnalysisProgress:
        """Return measured frame progress and runtime metrics for an authorized session."""
        session = self.get_analysis(db, session_id, requesting_user=requesting_user)
        if session.status == SessionStatus.COMPLETED.value:
            percent = 100.0
        elif session.total_frames and session.total_frames > 0:
            percent = round(min(99.0, (session.frames_processed / session.total_frames) * 100.0), 2)
        else:
            percent = 0.0

        return AnalysisProgress(
            session_id=session.id,
            status=session.status,
            frames_processed=session.frames_processed,
            total_frames=session.total_frames,
            progress_percent=percent,
            cancel_requested=session.cancel_requested,
            avg_fps=session.avg_fps,
            avg_latency_ms=session.avg_latency_ms,
            error_message=session.error_message,
        )

    def request_cancel(
        self,
        db: Session,
        session_id: int,
        *,
        requesting_user: User,
    ) -> AnalysisSession:
        """Cancel a queued session immediately or signal cancellation to an active worker."""
        self.get_analysis(db, session_id, requesting_user=requesting_user)

        stmt = select(AnalysisSession).where(AnalysisSession.id == session_id).with_for_update()
        session = db.execute(stmt).scalar_one()
        if session.status not in _CANCELLABLE_STATUSES:
            db.rollback()
            raise AppError(
                status_code=409,
                code="ANALYSIS_NOT_CANCELLABLE",
                message=f"'{session.status}' durumundaki analiz iptal edilemez.",
            )

        session.cancel_requested = True
        if session.status in {SessionStatus.PENDING.value, SessionStatus.QUEUED.value}:
            now = datetime.now(UTC)
            session.status = SessionStatus.CANCELLED.value
            session.locked_by = None
            session.locked_at = None
            session.ended_at = now

        db.commit()
        db.refresh(session)
        return session
