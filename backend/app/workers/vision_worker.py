"""Long-lived single-concurrency Vision worker processing PostgreSQL queued analyses."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from roadguard_vision.config import ModelClassMismatchError
from roadguard_vision.errors import (
    EvidenceWriteError,
    ModelHashMismatchError,
    ModelUnavailableError,
    SourceOpenError,
)
from roadguard_vision.types import FrameResult
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.models.analysis_session import AnalysisSession
from app.models.app_setting import AppSetting
from app.models.enums import SessionStatus
from app.models.system_error import SystemErrorLog
from app.services.detection_persistence import DetectionPersistenceService
from app.services.job_queue import JobQueueService
from app.services.priority_service import PriorityService
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionAdapter, VisionExecutionResult

logger = logging.getLogger(__name__)

ResultHandler = Callable[[Session, AnalysisSession, VisionExecutionResult], None]

_PERMANENT_ERROR_TYPES = (
    SourceOpenError,
    ModelUnavailableError,
    ModelHashMismatchError,
    ModelClassMismatchError,
    ValueError,
)


def build_worker_id(prefix: str = "vision") -> str:
    """Return a unique worker identifier safe for PostgreSQL `locked_by` columns."""
    host = socket.gethostname()[:48]
    return f"{prefix}-{host}-{os.getpid()}-{uuid4().hex[:6]}"


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, _PERMANENT_ERROR_TYPES):
        return False
    if isinstance(exc, AppError):
        return exc.status_code >= 500
    if isinstance(exc, (EvidenceWriteError, SQLAlchemyError, OSError, RuntimeError)):
        return True
    return False


class VisionWorker:
    """Polls PostgreSQL queue sequentially (`concurrency=1`) while keeping the model warm."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        job_queue: JobQueueService,
        vision_adapter: VisionAdapter,
        *,
        worker_id: str | None = None,
        poll_interval_seconds: float = 1.0,
        heartbeat_every_n_frames: int = 5,
        stale_lock_seconds: int = 120,
        stale_check_interval_seconds: float = 30.0,
        result_handler: ResultHandler | None = None,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive.")
        if heartbeat_every_n_frames < 1:
            raise ValueError("heartbeat_every_n_frames must be >= 1.")
        if stale_lock_seconds < 1:
            raise ValueError("stale_lock_seconds must be >= 1.")

        self._session_factory = session_factory
        self._job_queue = job_queue
        self._adapter = vision_adapter
        self._worker_id = (worker_id or build_worker_id()).strip()
        self._poll_interval_seconds = poll_interval_seconds
        self._heartbeat_every_n_frames = heartbeat_every_n_frames
        self._stale_lock_seconds = stale_lock_seconds
        self._stale_check_interval_seconds = stale_check_interval_seconds
        self._result_handler = result_handler

        self._shutdown_event = threading.Event()
        self._started = False
        self._last_stale_check_ts = 0.0

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_event.is_set()

    def request_shutdown(self) -> None:
        """Signal the worker loop and any active frame processing to stop cleanly."""
        self._shutdown_event.set()

    def startup(self) -> None:
        """Load the YOLO model once and recover any expired PROCESSING locks."""
        self._adapter.load_model()
        self._recover_stale_jobs_safe()
        self._publish_worker_heartbeat(state="idle")
        self._started = True
        logger.info(
            "VisionWorker initialized: worker_id=%s device=%s",
            self._worker_id,
            self._adapter.device,
        )

    def _publish_worker_heartbeat(self, *, state: str = "idle") -> None:
        now_utc = datetime.now(UTC)
        payload = {
            "worker_id": self._worker_id,
            "device": self._adapter.device,
            "state": state,
            "last_heartbeat_utc": now_utc.isoformat(),
        }
        try:
            with self._session_factory() as db:
                stmt = (
                    pg_insert(AppSetting)
                    .values(
                        key="vision_worker_heartbeat",
                        value=payload,
                        updated_by=None,
                        updated_at=now_utc,
                    )
                    .on_conflict_do_update(
                        index_elements=["key"],
                        set_={
                            "value": payload,
                            "updated_by": None,
                            "updated_at": now_utc,
                        },
                    )
                )
                db.execute(stmt)
                db.commit()
        except SQLAlchemyError as exc:
            logger.debug("Worker heartbeat update skipped: %s", type(exc).__name__)

    def _recover_stale_jobs_safe(self) -> None:
        try:
            with self._session_factory() as db:
                requeued, failed = self._job_queue.recover_stale_jobs(
                    db,
                    stale_after_seconds=self._stale_lock_seconds,
                )
            self._last_stale_check_ts = time.monotonic()
            if requeued or failed:
                logger.warning(
                    "Recovered stale jobs: requeued=%d failed=%d",
                    requeued,
                    failed,
                )
        except SQLAlchemyError as exc:
            logger.error("Stale-job recovery skipped due to DB error: %s", type(exc).__name__)

    def _record_system_error(self, message: str) -> None:
        try:
            with self._session_factory() as db:
                db.add(
                    SystemErrorLog(
                        component="vision_worker",
                        level="ERROR",
                        message=message[:2000],
                    )
                )
                db.commit()
        except SQLAlchemyError as exc:
            logger.error("Failed to persist system_errors entry: %s", type(exc).__name__)

    def process_next_job(self) -> bool:
        """Claim and execute at most one queued job. Returns True if a job was processed."""
        if not self._started:
            self.startup()

        now_mono = time.monotonic()
        if now_mono - self._last_stale_check_ts >= self._stale_check_interval_seconds:
            self._recover_stale_jobs_safe()

        try:
            with self._session_factory() as claim_db:
                job = self._job_queue.claim_next_job(claim_db, self._worker_id)
        except SQLAlchemyError as exc:
            logger.error("Failed to poll queue due to DB error: %s", type(exc).__name__)
            return False

        if job is None:
            return False

        logger.info(
            "Claimed analysis session_id=%s source_type=%s attempt=%d/%d",
            job.id,
            job.source_type,
            job.attempt_count,
            job.max_attempts,
        )

        ownership_lost = False
        cancel_detected = False
        stopped_by_shutdown = False
        observed_frames = 0

        def _should_stop() -> bool:
            nonlocal stopped_by_shutdown
            if self._shutdown_event.is_set():
                stopped_by_shutdown = True
                return True
            return ownership_lost or cancel_detected

        def _on_frame(frame_result: FrameResult) -> None:
            nonlocal ownership_lost, cancel_detected, observed_frames
            observed_frames = frame_result.packet.frame_index + 1
            should_sync = (
                observed_frames == 1 or observed_frames % self._heartbeat_every_n_frames == 0
            )
            if not should_sync:
                return

            try:
                with self._session_factory() as hb_db:
                    still_owned = self._job_queue.update_heartbeat(
                        hb_db,
                        job.id,
                        self._worker_id,
                        frames_processed=observed_frames,
                    )
                    if not still_owned:
                        ownership_lost = True
                        logger.warning(
                            "Worker %s lost ownership of session_id=%s; aborting run.",
                            self._worker_id,
                            job.id,
                        )
                        return

                    if self._job_queue.is_cancel_requested(hb_db, job.id):
                        cancel_detected = True
                        logger.info(
                            "Cancellation detected for active session_id=%s at frame %d.",
                            job.id,
                            observed_frames,
                        )
            except SQLAlchemyError as exc:
                logger.warning(
                    "Heartbeat DB check failed for session_id=%s (%s); continuing frame loop.",
                    job.id,
                    type(exc).__name__,
                )

        try:
            result = self._adapter.run_session(
                job,
                on_frame=_on_frame,
                should_stop=_should_stop,
            )

            if ownership_lost:
                logger.warning(
                    "Skipping completion writes for session_id=%s after ownership loss.",
                    job.id,
                )
                return True

            with self._session_factory() as finish_db:
                is_cancelled = (
                    cancel_detected
                    or result.cancelled
                    or self._job_queue.is_cancel_requested(finish_db, job.id)
                )
                if is_cancelled:
                    updated = self._job_queue.mark_cancelled(
                        finish_db,
                        job.id,
                        self._worker_id,
                        frames_processed=result.frames_processed,
                    )
                    logger.info(
                        "Session cancelled session_id=%s frames=%d updated=%s",
                        job.id,
                        result.frames_processed,
                        updated,
                    )
                elif stopped_by_shutdown and (
                    job.source_type != "IMAGE" or result.frames_processed == 0
                ):
                    status_after = self._job_queue.mark_failed(
                        finish_db,
                        job.id,
                        self._worker_id,
                        error_message=(
                            "Worker kapatıldığı için analiz durduruldu ve tekrar kuyruklanabilir."
                        ),
                        retryable=True,
                    )
                    logger.info(
                        "Session stopped due to worker shutdown session_id=%s status=%s",
                        job.id,
                        status_after,
                    )
                else:
                    locked_job = finish_db.execute(
                        select(AnalysisSession)
                        .where(
                            AnalysisSession.id == job.id,
                            AnalysisSession.status == SessionStatus.PROCESSING.value,
                            AnalysisSession.locked_by == self._worker_id,
                        )
                        .with_for_update()
                    ).scalar_one_or_none()

                    if locked_job is None:
                        ownership_lost = True
                        finish_db.rollback()
                        logger.warning(
                            "Skipped persistence and mark_completed for session_id=%s; "
                            "ownership lost before commit.",
                            job.id,
                        )
                        return True

                    if self._result_handler is not None:
                        self._result_handler(finish_db, locked_job, result)

                    now_utc = datetime.now(UTC)
                    locked_job.status = SessionStatus.COMPLETED.value
                    locked_job.frames_processed = result.frames_processed
                    locked_job.avg_fps = result.avg_fps
                    locked_job.avg_latency_ms = result.avg_inference_ms
                    locked_job.error_message = None
                    locked_job.locked_by = None
                    locked_job.locked_at = None
                    locked_job.heartbeat_at = now_utc
                    locked_job.ended_at = now_utc
                    finish_db.commit()

                    logger.info(
                        "Session completed session_id=%s frames=%d events=%d fps=%.2f",
                        job.id,
                        result.frames_processed,
                        len(result.events),
                        result.avg_fps,
                    )
        except Exception as exc:
            error_summary = f"{type(exc).__name__}: {exc}"
            logger.exception("Job execution failed for session_id=%s: %s", job.id, error_summary)

            if ownership_lost:
                logger.warning(
                    "Skipping error state update for session_id=%s because ownership was lost.",
                    job.id,
                )
                return True

            self._record_system_error(f"session_id={job.id} {error_summary}")
            retryable = _is_retryable_error(exc)
            try:
                with self._session_factory() as err_db:
                    resulting_status = self._job_queue.mark_failed(
                        err_db,
                        job.id,
                        self._worker_id,
                        error_message=error_summary,
                        retryable=retryable,
                    )
                    logger.info(
                        "Session error recorded session_id=%s status=%s retryable=%s",
                        job.id,
                        resulting_status,
                        retryable,
                    )
            except SQLAlchemyError as db_exc:
                logger.error(
                    "Failed to mark session_id=%s as failed due to DB error: %s",
                    job.id,
                    type(db_exc).__name__,
                )

        return True

    def run_forever(self, *, max_cycles: int | None = None) -> None:
        """Continuously poll for queued jobs until shutdown or `max_cycles` idle/job loops."""
        cycles = 0
        try:
            self.startup()
            while not self._shutdown_event.is_set():
                if max_cycles is not None and cycles >= max_cycles:
                    break
                cycles += 1
                worked = self.process_next_job()
                if not worked and not self._shutdown_event.is_set():
                    self._publish_worker_heartbeat(state="idle")
                    self._shutdown_event.wait(timeout=self._poll_interval_seconds)
        finally:
            self.close()

    def close(self) -> None:
        """Release model weights and CUDA cache cleanly."""
        self._adapter.close()
        self._started = False


def _install_signal_handlers(worker: VisionWorker) -> None:
    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; requesting graceful VisionWorker shutdown.", signum)
        worker.request_shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)


def _build_worker_from_settings(
    settings: Settings,
    *,
    worker_id: str | None = None,
) -> tuple[VisionWorker, Callable[[], None]]:
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    storage = StorageService(
        settings.resolved_storage_root,
        max_image_bytes=settings.max_image_upload_mb * 1024 * 1024,
        max_video_bytes=settings.max_video_upload_mb * 1024 * 1024,
        min_free_disk_bytes=settings.min_free_disk_mb * 1024 * 1024,
    )
    adapter = VisionAdapter(
        storage,
        weights_path=settings.resolved_model_weights_path,
        classes_config_path=settings.resolved_model_classes_config_path,
        device=settings.vision_device,
        min_track_frames=settings.vision_min_track_frames,
    )
    priority_service = PriorityService.from_yaml(settings.resolved_priority_config_path)
    persistence_service = DetectionPersistenceService(storage, priority_service)

    def _persist_results(
        db: Session,
        session: AnalysisSession,
        result: VisionExecutionResult,
    ) -> None:
        persistence_service.persist_execution_result(db, session, result, commit=False)

    worker = VisionWorker(
        session_factory,
        JobQueueService(),
        adapter,
        worker_id=worker_id,
        poll_interval_seconds=settings.worker_poll_interval_seconds,
        heartbeat_every_n_frames=settings.worker_heartbeat_every_n_frames,
        stale_lock_seconds=settings.worker_stale_lock_seconds,
        stale_check_interval_seconds=settings.worker_stale_check_interval_seconds,
        result_handler=_persist_results,
    )
    return worker, engine.dispose


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m app.workers.vision_worker`."""
    parser = argparse.ArgumentParser(
        prog="python -m app.workers.vision_worker",
        description="RoadGuard uzun ömürlü YOLOv8/ByteTrack analiz worker servisi.",
    )
    parser.add_argument("--worker-id", type=str, default=None, help="Özel worker kimliği.")
    parser.add_argument(
        "--once",
        action="store_true",
        help="En fazla bir iş döngüsü çalıştırıp çık.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = get_settings()
    configure_logging(settings.log_level)

    worker, dispose_engine = _build_worker_from_settings(settings, worker_id=args.worker_id)
    _install_signal_handlers(worker)

    try:
        if args.once:
            worker.startup()
            worker.process_next_job()
        else:
            worker.run_forever()
        return 0
    except KeyboardInterrupt:
        worker.request_shutdown()
        return 130
    except Exception as exc:
        logger.exception("Fatal VisionWorker startup error: %s", exc)
        return 1
    finally:
        worker.close()
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
