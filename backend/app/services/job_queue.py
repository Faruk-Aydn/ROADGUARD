"""PostgreSQL-backed job queue using atomic SKIP LOCKED leasing and short transactions."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.enums import SessionStatus

_TERMINAL_STATUSES = frozenset(
    {
        SessionStatus.COMPLETED.value,
        SessionStatus.FAILED.value,
        SessionStatus.CANCELLED.value,
        SessionStatus.STOPPED.value,
    }
)


class JobQueueService:
    """Coordinates PostgreSQL queue transitions for Vision analysis sessions."""

    def enqueue(
        self,
        db: Session,
        session: AnalysisSession,
        *,
        commit: bool = True,
    ) -> AnalysisSession:
        """Transition a PENDING session into QUEUED state for worker pickup."""
        if session.status != SessionStatus.PENDING.value:
            raise AppError(
                status_code=409,
                code="INVALID_SESSION_STATE",
                message=f"'{session.status}' durumundaki oturum kuyruğa alınamaz.",
            )
        session.status = SessionStatus.QUEUED.value
        session.error_message = None
        if commit:
            db.commit()
            db.refresh(session)
        else:
            db.flush()
        return session

    def claim_next_job(self, db: Session, worker_id: str) -> AnalysisSession | None:
        """Atomically lease the oldest QUEUED job using FOR UPDATE SKIP LOCKED."""
        normalized_worker = worker_id.strip()
        if not normalized_worker:
            raise ValueError("worker_id must be a non-empty identifier.")

        now = datetime.now(UTC)
        stmt = (
            select(AnalysisSession)
            .where(
                AnalysisSession.status == SessionStatus.QUEUED.value,
                AnalysisSession.cancel_requested.is_(False),
                AnalysisSession.attempt_count < AnalysisSession.max_attempts,
            )
            .order_by(AnalysisSession.created_at.asc(), AnalysisSession.id.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = db.execute(stmt).scalar_one_or_none()
        if job is None:
            db.rollback()
            return None

        job.status = SessionStatus.PROCESSING.value
        job.locked_by = normalized_worker
        job.locked_at = now
        job.heartbeat_at = now
        if job.started_at is None:
            job.started_at = now
        job.attempt_count += 1

        db.commit()
        db.refresh(job)
        return job

    def update_heartbeat(
        self,
        db: Session,
        session_id: int,
        worker_id: str,
        *,
        frames_processed: int | None = None,
        total_frames: int | None = None,
    ) -> bool:
        """Refresh worker heartbeat and optional frame counters without holding a long lock."""
        values: dict[str, object] = {"heartbeat_at": datetime.now(UTC)}
        if frames_processed is not None:
            values["frames_processed"] = frames_processed
        if total_frames is not None:
            values["total_frames"] = total_frames

        stmt = (
            update(AnalysisSession)
            .where(
                AnalysisSession.id == session_id,
                AnalysisSession.status == SessionStatus.PROCESSING.value,
                AnalysisSession.locked_by == worker_id.strip(),
            )
            .values(**values)
        )
        result = db.execute(stmt)
        db.commit()
        return (result.rowcount or 0) > 0

    def is_cancel_requested(self, db: Session, session_id: int) -> bool:
        """Return whether cancellation has been requested for `session_id`."""
        stmt = select(AnalysisSession.cancel_requested).where(AnalysisSession.id == session_id)
        flag = db.execute(stmt).scalar_one_or_none()
        return bool(flag)

    def get_control_flags(self, db: Session, session_id: int) -> tuple[bool, bool]:
        """Return (cancel_requested, pause_requested) for `session_id` in one query."""
        row = db.execute(
            select(AnalysisSession.cancel_requested, AnalysisSession.pause_requested).where(
                AnalysisSession.id == session_id
            )
        ).one_or_none()
        if row is None:
            return False, False
        return bool(row[0]), bool(row[1])

    def mark_completed(
        self,
        db: Session,
        session_id: int,
        worker_id: str,
        *,
        frames_processed: int,
        avg_fps: float | None = None,
        avg_latency_ms: float | None = None,
    ) -> bool:
        """Mark a leased PROCESSING session as COMPLETED and release its worker lock."""
        now = datetime.now(UTC)
        stmt = (
            update(AnalysisSession)
            .where(
                AnalysisSession.id == session_id,
                AnalysisSession.status == SessionStatus.PROCESSING.value,
                AnalysisSession.locked_by == worker_id.strip(),
            )
            .values(
                status=SessionStatus.COMPLETED.value,
                frames_processed=frames_processed,
                avg_fps=avg_fps,
                avg_latency_ms=avg_latency_ms,
                error_message=None,
                locked_by=None,
                locked_at=None,
                heartbeat_at=now,
                ended_at=now,
            )
        )
        result = db.execute(stmt)
        db.commit()
        return (result.rowcount or 0) > 0

    def mark_cancelled(
        self,
        db: Session,
        session_id: int,
        worker_id: str | None = None,
        *,
        frames_processed: int | None = None,
    ) -> bool:
        """Mark an active or queued session as CANCELLED (terminal)."""
        now = datetime.now(UTC)
        values: dict[str, object] = {
            "status": SessionStatus.CANCELLED.value,
            "cancel_requested": True,
            "locked_by": None,
            "locked_at": None,
            "heartbeat_at": now,
            "ended_at": now,
        }
        if frames_processed is not None:
            values["frames_processed"] = frames_processed

        conditions = [AnalysisSession.id == session_id]
        if worker_id is not None:
            conditions.extend(
                [
                    AnalysisSession.status == SessionStatus.PROCESSING.value,
                    AnalysisSession.locked_by == worker_id.strip(),
                ]
            )
        else:
            conditions.append(
                AnalysisSession.status.in_(
                    [SessionStatus.PENDING.value, SessionStatus.QUEUED.value]
                )
            )

        stmt = update(AnalysisSession).where(*conditions).values(**values)
        result = db.execute(stmt)
        db.commit()
        return (result.rowcount or 0) > 0

    def mark_failed(
        self,
        db: Session,
        session_id: int,
        worker_id: str,
        *,
        error_message: str,
        retryable: bool = False,
    ) -> str | None:
        """Record failure and re-queue only if retryable and under max_attempts."""
        stmt = (
            select(AnalysisSession)
            .where(
                AnalysisSession.id == session_id,
                AnalysisSession.status == SessionStatus.PROCESSING.value,
                AnalysisSession.locked_by == worker_id.strip(),
            )
            .with_for_update()
        )
        job = db.execute(stmt).scalar_one_or_none()
        if job is None:
            db.rollback()
            return None

        now = datetime.now(UTC)
        safe_message = (
            error_message.strip()[:2000] if error_message else "Bilinmeyen worker hatası."
        )
        job.error_message = safe_message
        job.locked_by = None
        job.locked_at = None
        job.heartbeat_at = now

        if job.cancel_requested:
            job.status = SessionStatus.CANCELLED.value
            job.ended_at = now
        elif retryable and job.attempt_count < job.max_attempts:
            job.status = SessionStatus.QUEUED.value
        else:
            job.status = SessionStatus.FAILED.value
            job.ended_at = now

        db.commit()
        return job.status

    def recover_stale_jobs(
        self,
        db: Session,
        *,
        stale_after_seconds: int = 120,
    ) -> tuple[int, int]:
        """Recover PROCESSING jobs whose worker heartbeat expired."""
        if stale_after_seconds < 1:
            raise ValueError("stale_after_seconds must be >= 1.")

        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=stale_after_seconds)
        stmt = (
            select(AnalysisSession)
            .where(
                AnalysisSession.status == SessionStatus.PROCESSING.value,
                (AnalysisSession.heartbeat_at < cutoff)
                | (
                    AnalysisSession.heartbeat_at.is_(None)
                    & (AnalysisSession.locked_at < cutoff)
                ),
            )
            .order_by(AnalysisSession.created_at.asc(), AnalysisSession.id.asc())
            .with_for_update(skip_locked=True)
        )
        stale_jobs = db.execute(stmt).scalars().all()
        if not stale_jobs:
            db.rollback()
            return 0, 0

        requeued = 0
        failed = 0
        for job in stale_jobs:
            job.locked_by = None
            job.locked_at = None
            job.heartbeat_at = now
            if job.cancel_requested:
                job.status = SessionStatus.CANCELLED.value
                job.ended_at = now
            elif job.attempt_count < job.max_attempts:
                job.status = SessionStatus.QUEUED.value
                job.error_message = "Worker yanıt vermedi; iş yeniden kuyruğa alındı."
                requeued += 1
            else:
                job.status = SessionStatus.FAILED.value
                job.ended_at = now
                job.error_message = "Maksimum yeniden deneme sınırı aşıldı."
                failed += 1

        db.commit()
        return requeued, failed

    @staticmethod
    def is_terminal_status(status: str) -> bool:
        return status in _TERMINAL_STATUSES
