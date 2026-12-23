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

import cv2
from roadguard_vision.config import ModelClassMismatchError
from roadguard_vision.errors import (
    EvidenceWriteError,
    ModelHashMismatchError,
    ModelUnavailableError,
    SourceOpenError,
)
from roadguard_vision.pipeline.pipeline import RecordedEvent
from roadguard_vision.types import FrameResult
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.models.analysis_session import AnalysisSession
from app.models.app_setting import AppSetting
from app.models.enums import SessionStatus, SourceType
from app.models.system_error import SystemErrorLog
from app.services.detection_persistence import DetectionPersistenceService
from app.services.job_queue import JobQueueService
from app.services.live_frames import LiveFrameStore
from app.services.live_recording import LiveRecorder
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


class _LivePublisher:
    """Throttled publisher of annotated frames and running metrics for live viewers."""

    def __init__(
        self,
        store: LiveFrameStore | None,
        session_id: int,
        *,
        min_interval: float,
        max_width: int,
    ) -> None:
        self._store = store
        self._session_id = session_id
        self._min_interval = min_interval
        self._max_width = max_width
        self._last_ts = 0.0
        self._paused = False
        self._events = 0
        self._by_class: dict[str, int] = {}
        self._recent: list[dict[str, object]] = []
        self._meta: dict[str, object] = {}

    def publish(self, frame_result: FrameResult) -> None:
        if self._store is None:
            return
        for event in frame_result.new_events:
            self._events += 1
            name = event.raw_class_name
            self._by_class[name] = self._by_class.get(name, 0) + 1
            self._recent.insert(
                0,
                {
                    "event_key": event.event_key,
                    "damage_type": event.damage_type.value,
                    "raw_class_name": name,
                    "confidence": round(float(event.confidence), 4),
                    "detected_at_utc": event.detected_at_utc.isoformat(),
                },
            )
            del self._recent[10:]

        now = time.monotonic()
        if not frame_result.new_events and now - self._last_ts < self._min_interval:
            return
        self._last_ts = now
        try:
            image = frame_result.annotated_image
            height, width = image.shape[:2]
            if width > self._max_width:
                scale = self._max_width / width
                image = cv2.resize(
                    image, (self._max_width, int(height * scale)), interpolation=cv2.INTER_AREA
                )
            ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                return
            metrics = frame_result.metrics
            self._meta = {
                "frame_index": frame_result.packet.frame_index,
                "fps": round(float(metrics.fps), 2),
                "inference_ms": round(float(metrics.inference_ms), 2),
                "total_ms": round(float(metrics.total_ms), 2),
                "detections_in_frame": len(frame_result.detections),
                "events_total": self._events,
                "events_by_class": dict(self._by_class),
                "recent_events": list(self._recent),
                "paused": False,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            }
            self._store.publish(self._session_id, buffer.tobytes(), self._meta)
        except OSError as exc:
            logger.debug("Live frame publish skipped: %s", type(exc).__name__)

    def publish_paused(self, paused: bool) -> None:
        if self._store is None or paused == self._paused:
            return
        self._paused = paused
        try:
            meta = dict(self._meta)
            meta["paused"] = paused
            meta["updated_at_utc"] = datetime.now(UTC).isoformat()
            self._store.publish_meta(self._session_id, meta)
        except OSError as exc:
            logger.debug("Live pause publish skipped: %s", type(exc).__name__)

    def clear(self) -> None:
        if self._store is not None:
            self._store.clear(self._session_id)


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
        live_store: LiveFrameStore | None = None,
        live_max_fps: float = 12.0,
        live_max_width: int = 960,
        discard_inputs: bool = False,
        checkpoint_interval_seconds: float = 15.0,
        recorder_factory: Callable[[int], LiveRecorder] | None = None,
        raw_recorder_factory: Callable[[int], LiveRecorder] | None = None,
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
        self._live_store = live_store
        self._live_min_interval = 1.0 / live_max_fps if live_max_fps > 0 else 0.0
        self._live_max_width = live_max_width
        self._discard_inputs = discard_inputs
        self._checkpoint_interval = checkpoint_interval_seconds
        self._recorder_factory = recorder_factory
        self._raw_recorder_factory = raw_recorder_factory
        self._last_busy_heartbeat_ts = 0.0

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

    def _discard_processed_input(self, session_id: int, relative_path: str | None) -> None:
        """Remove the uploaded source once it is no longer needed (privacy / disk)."""
        if not self._discard_inputs or not relative_path:
            return
        if not self._adapter.discard_input(relative_path):
            return
        try:
            with self._session_factory() as db:
                db.execute(
                    update(AnalysisSession)
                    .where(AnalysisSession.id == session_id)
                    .values(input_file_path=None)
                )
                db.commit()
        except SQLAlchemyError as exc:
            logger.warning("Could not clear input path for session_id=%s: %s", session_id, exc)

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
        pause_requested = False
        stopped_by_shutdown = False
        observed_frames = 0
        # A live camera has no natural end: "stop" finishes it normally and keeps detections.
        # A real-time replay of a recorded video behaves the same way: events are saved while
        # it plays (so the map fills in as during a drive) and "stop" keeps them.
        is_camera = job.source_type == SourceType.CAMERA.value
        is_replay = bool(getattr(job, "realtime_replay", False)) and not is_camera
        graceful_stop = is_camera or is_replay
        live = _LivePublisher(
            self._live_store,
            job.id,
            min_interval=self._live_min_interval,
            max_width=self._live_max_width,
        )
        recorder = (
            self._recorder_factory(job.id)
            if is_camera and self._recorder_factory is not None
            else None
        )
        raw_recorder = (
            self._raw_recorder_factory(job.id)
            if is_camera and self._raw_recorder_factory is not None
            else None
        )

        def _should_stop() -> bool:
            nonlocal stopped_by_shutdown
            if self._shutdown_event.is_set():
                stopped_by_shutdown = True
                return True
            return ownership_lost or cancel_detected

        def _sync_control(frames: int) -> None:
            nonlocal ownership_lost, cancel_detected, pause_requested
            with self._session_factory() as hb_db:
                still_owned = self._job_queue.update_heartbeat(
                    hb_db,
                    job.id,
                    self._worker_id,
                    frames_processed=frames,
                )
                if not still_owned:
                    ownership_lost = True
                    logger.warning(
                        "Worker %s lost ownership of session_id=%s; aborting run.",
                        self._worker_id,
                        job.id,
                    )
                    return
                cancel_flag, pause_flag = self._job_queue.get_control_flags(hb_db, job.id)
                pause_requested = pause_flag
                if cancel_flag and not cancel_detected:
                    cancel_detected = True
                    logger.info(
                        "Stop/cancel detected for active session_id=%s at frame %d.",
                        job.id,
                        frames,
                    )
            now_mono = time.monotonic()
            if now_mono - self._last_busy_heartbeat_ts >= 10.0:
                self._last_busy_heartbeat_ts = now_mono
                self._publish_worker_heartbeat(state="busy")

        def _wait_while_paused(frames: int) -> None:
            while (
                pause_requested
                and not cancel_detected
                and not ownership_lost
                and not self._shutdown_event.is_set()
            ):
                live.publish_paused(True)
                self._shutdown_event.wait(timeout=0.25)
                try:
                    _sync_control(frames)
                except SQLAlchemyError:
                    pass
            live.publish_paused(False)

        pending_records: list[RecordedEvent] = []
        last_checkpoint_ts = time.monotonic()

        def _checkpoint() -> None:
            """Persist events gathered so far (camera sessions have no natural end)."""
            nonlocal last_checkpoint_ts
            last_checkpoint_ts = time.monotonic()
            if not pending_records or self._result_handler is None or ownership_lost:
                return
            batch = tuple(pending_records)
            try:
                with self._session_factory() as cp_db:
                    locked = cp_db.execute(
                        select(AnalysisSession)
                        .where(
                            AnalysisSession.id == job.id,
                            AnalysisSession.status == SessionStatus.PROCESSING.value,
                            AnalysisSession.locked_by == self._worker_id,
                        )
                        .with_for_update()
                    ).scalar_one_or_none()
                    if locked is None:
                        return
                    self._result_handler(
                        cp_db,
                        locked,
                        VisionExecutionResult(
                            session_id=job.id,
                            source_type=job.source_type,
                            frames_processed=observed_frames,
                            frames_with_detections=0,
                            total_detections=len(batch),
                            avg_fps=0.0,
                            avg_inference_ms=0.0,
                            avg_total_ms=0.0,
                            cancelled=False,
                            device=self._adapter.device,
                            events=batch,
                            evidence_root=None,
                        ),
                    )
                    cp_db.commit()
                del pending_records[: len(batch)]
                logger.info("Checkpointed %d events for session_id=%s", len(batch), job.id)
            except Exception as exc:  # noqa: BLE001 - retried at next checkpoint / final save
                logger.warning(
                    "Checkpoint failed for session_id=%s (%s); will retry.",
                    job.id,
                    type(exc).__name__,
                )

        def _on_frame(frame_result: FrameResult) -> None:
            nonlocal observed_frames
            observed_frames = frame_result.packet.frame_index + 1
            live.publish(frame_result)
            if recorder is not None:
                recorder.write(frame_result.annotated_image)
            if raw_recorder is not None:
                raw_recorder.write(frame_result.packet.image)
            if graceful_stop:
                pending_records.extend(frame_result.new_records)
                if time.monotonic() - last_checkpoint_ts >= self._checkpoint_interval:
                    _checkpoint()
            should_sync = (
                observed_frames == 1 or observed_frames % self._heartbeat_every_n_frames == 0
            )
            if not should_sync:
                return

            try:
                _sync_control(observed_frames)
            except SQLAlchemyError as exc:
                logger.warning(
                    "Heartbeat DB check failed for session_id=%s (%s); continuing frame loop.",
                    job.id,
                    type(exc).__name__,
                )
            if pause_requested:
                _wait_while_paused(observed_frames)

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
                is_cancelled = not graceful_stop and (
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
                    if updated:
                        self._discard_processed_input(job.id, job.input_file_path)
                    logger.info(
                        "Session cancelled session_id=%s frames=%d updated=%s",
                        job.id,
                        result.frames_processed,
                        updated,
                    )
                elif stopped_by_shutdown and is_replay and not cancel_detected:
                    # Only part of the video was played: keep what was found, but do not
                    # report the session as completed. The input file is kept as well.
                    _checkpoint()
                    status_after = self._job_queue.mark_failed(
                        finish_db,
                        job.id,
                        self._worker_id,
                        error_message=(
                            "Worker kapatıldığı için oynatma yarıda kaldı. O ana kadar kaydedilen "
                            "tespitler korundu; tamamı için videoyu yeniden yükleyin."
                        ),
                        retryable=False,
                    )
                    logger.info(
                        "Replay interrupted by worker shutdown session_id=%s status=%s",
                        job.id,
                        status_after,
                    )
                elif (
                    stopped_by_shutdown
                    and not graceful_stop
                    and (job.source_type != "IMAGE" or result.frames_processed == 0)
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
                    self._discard_processed_input(job.id, job.input_file_path)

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
        finally:
            if recorder is not None:
                recorder.close()
            if raw_recorder is not None:
                raw_recorder.close()
            live.clear()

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
        fusion_config_path=settings.resolved_fusion_config_path,
    )
    priority_service = PriorityService.from_yaml(settings.resolved_priority_config_path)
    persistence_service = DetectionPersistenceService(
        storage, priority_service, stream_delay_s=settings.live_stream_delay_ms / 1000.0
    )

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
        live_store=LiveFrameStore(settings.resolved_storage_root),
        discard_inputs=settings.delete_uploads_after_processing,
        recorder_factory=(
            (
                lambda session_id: LiveRecorder(
                    settings.resolved_storage_root, session_id, fps=settings.live_record_fps
                )
            )
            if settings.live_record_video
            else None
        ),
        raw_recorder_factory=(
            (
                lambda session_id: LiveRecorder(
                    settings.resolved_storage_root,
                    session_id,
                    fps=settings.live_record_fps,
                    kind="raw",
                )
            )
            if settings.live_record_video and settings.live_record_raw
            else None
        ),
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
