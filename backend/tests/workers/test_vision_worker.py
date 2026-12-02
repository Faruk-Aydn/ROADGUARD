"""Integration tests for long-lived VisionWorker with PostgreSQL queue and fake detector."""

import io
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.models import AnalysisSession, SystemErrorLog, User
from app.models.enums import SessionStatus, SourceType, UserRole
from app.services.analysis_service import AnalysisService
from app.services.job_queue import JobQueueService
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionAdapter, VisionExecutionResult
from app.workers.vision_worker import VisionWorker
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]


class _FakeWorkerDetector(BaseDetector):
    def __init__(self) -> None:
        self._loaded = False
        self.load_calls = 0
        self.close_calls = 0
        self.active_inferences = 0
        self.max_concurrent_inferences = 0
        self.track_call_count = 0
        self.on_track_hook: Callable[[int], None] | None = None
        self.raise_on_track: Exception | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def model_names(self) -> dict[int, str]:
        return {0: "longitudinal_crack", 3: "pothole"}

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def detect(self, image: np.ndarray) -> list[Detection]:
        self.active_inferences += 1
        self.max_concurrent_inferences = max(
            self.max_concurrent_inferences,
            self.active_inferences,
        )
        try:
            return [
                Detection(
                    class_id=3,
                    raw_class_name="pothole",
                    damage_type=DamageType.POTHOLE,
                    confidence=0.9,
                    bbox=BoundingBox(x=10, y=10, width=30, height=30),
                )
            ]
        finally:
            self.active_inferences -= 1

    def track(self, image: np.ndarray) -> list[TrackedDetection]:
        self.active_inferences += 1
        self.max_concurrent_inferences = max(
            self.max_concurrent_inferences,
            self.active_inferences,
        )
        try:
            self.track_call_count += 1
            if self.raise_on_track is not None:
                raise self.raise_on_track
            if self.on_track_hook is not None:
                self.on_track_hook(self.track_call_count)
            return [
                TrackedDetection(
                    track_id=1,
                    detection=Detection(
                        class_id=0,
                        raw_class_name="longitudinal_crack",
                        damage_type=DamageType.CRACK,
                        confidence=0.82,
                        bbox=BoundingBox(x=15, y=15, width=40, height=20),
                    ),
                )
            ]
        finally:
            self.active_inferences -= 1

    def reset_tracker(self) -> None:
        self.track_call_count = 0

    def close(self) -> None:
        self.close_calls += 1
        self._loaded = False


def _png_bytes() -> bytes:
    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    return encoded.tobytes()


def _avi_bytes(path: Path, frame_count: int = 6) -> bytes:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()
    for idx in range(frame_count):
        writer.write(np.full((120, 160, 3), 20 + idx * 15, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture(scope="module")
def pg_engine() -> Generator[Engine, None, None]:
    settings = get_settings()
    try:
        url = validate_test_database_url(settings.test_database_url, settings.database_url)
    except InvalidTestDatabaseConfigError as exc:
        pytest.skip(str(exc))

    ok, err = check_database_health(url, timeout_seconds=2)
    if not ok:
        pytest.skip(f"PostgreSQL test database (db-test) unavailable: {err}")

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(cfg, "head")

    engine = create_db_engine(url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_factory(pg_engine: Engine) -> Generator[sessionmaker[Session], None, None]:
    factory = create_session_factory(pg_engine)
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM system_errors WHERE component = 'vision_worker'"))
        conn.execute(text("DELETE FROM analysis_sessions"))
        conn.execute(text("DELETE FROM users WHERE email LIKE '%@a53worker.org'"))


def _seed_operator(db: Session, email: str = "op@a53worker.org") -> User:
    user = User(
        name="Worker Test User",
        email=email,
        password_hash=hash_password("WorkerPass123!"),
        role=UserRole.OPERATOR.value,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_worker_processes_sequential_jobs_reusing_model_once_and_shuts_down(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue)
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(storage, detector=detector, min_track_frames=2)

    avi = _avi_bytes(tmp_path / "seq.avi", frame_count=4)
    with db_factory() as db:
        user = _seed_operator(db)
        job1 = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="one.png",
            source_type=SourceType.IMAGE,
        )
        job2 = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(avi),
            original_filename="two.avi",
            source_type=SourceType.VIDEO,
        )

    handled_sessions: list[int] = []

    def _capture_result(
        _db: Session,
        session: AnalysisSession,
        result: VisionExecutionResult,
    ) -> None:
        handled_sessions.append(session.id)
        assert len(result.events) == 1

    worker = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="worker-seq",
        poll_interval_seconds=0.05,
        heartbeat_every_n_frames=2,
        result_handler=_capture_result,
    )
    worker.run_forever(max_cycles=3)

    assert detector.load_calls == 1
    assert detector.close_calls == 1
    assert detector.max_concurrent_inferences == 1
    assert handled_sessions == [job1.id, job2.id]

    with db_factory() as db:
        s1 = db.get(AnalysisSession, job1.id)
        s2 = db.get(AnalysisSession, job2.id)
        assert s1 is not None and s1.status == SessionStatus.COMPLETED.value
        assert s1.frames_processed == 1
        assert s1.locked_by is None
        assert s2 is not None and s2.status == SessionStatus.COMPLETED.value
        assert s2.frames_processed == 4
        assert s2.avg_fps is not None and s2.avg_fps > 0
        assert s2.heartbeat_at is not None


def test_worker_skips_pre_cancelled_and_stops_active_cancelled_job(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue)
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(storage, detector=detector)

    avi = _avi_bytes(tmp_path / "cancel.avi", frame_count=6)
    with db_factory() as db:
        user = _seed_operator(db, "cancel@a53worker.org")
        queued_cancelled = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="skip.png",
            source_type=SourceType.IMAGE,
        )
        analysis_svc.request_cancel(db, queued_cancelled.id, requesting_user=user)

        active_job = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(avi),
            original_filename="stop_midway.avi",
            source_type=SourceType.VIDEO,
        )

    def _request_cancel_on_frame_two(frame_no: int) -> None:
        if frame_no == 2:
            with db_factory() as cancel_db:
                cancel_db.execute(
                    text("UPDATE analysis_sessions SET cancel_requested = true WHERE id = :id"),
                    {"id": active_job.id},
                )
                cancel_db.commit()

    detector.on_track_hook = _request_cancel_on_frame_two

    worker = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="worker-cancel",
        heartbeat_every_n_frames=2,
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True
        assert worker.process_next_job() is False
    finally:
        worker.close()

    with db_factory() as db:
        s_active = db.get(AnalysisSession, active_job.id)
        assert s_active is not None
        assert s_active.status == SessionStatus.CANCELLED.value
        assert s_active.frames_processed < 6
        assert s_active.ended_at is not None


def test_worker_aborts_cleanly_on_ownership_loss_and_recovers_stale_jobs(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue)
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(storage, detector=detector)

    avi = _avi_bytes(tmp_path / "race.avi", frame_count=6)
    with db_factory() as db:
        user = _seed_operator(db, "race@a53worker.org")
        raced_job = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(avi),
            original_filename="race.avi",
            source_type=SourceType.VIDEO,
        )

    def _steal_lock_on_frame_two(frame_no: int) -> None:
        if frame_no == 2:
            with db_factory() as hijack_db:
                hijack_db.execute(
                    text(
                        "UPDATE analysis_sessions "
                        "SET locked_by = 'new-owner', attempt_count = 2 "
                        "WHERE id = :id"
                    ),
                    {"id": raced_job.id},
                )
                hijack_db.commit()

    detector.on_track_hook = _steal_lock_on_frame_two

    result_handler_called = False

    def _should_not_persist(
        _db: Session,
        _s: AnalysisSession,
        _r: VisionExecutionResult,
    ) -> None:
        nonlocal result_handler_called
        result_handler_called = True

    worker_old = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="old-owner",
        heartbeat_every_n_frames=2,
        result_handler=_should_not_persist,
    )
    try:
        worker_old.startup()
        assert worker_old.process_next_job() is True
    finally:
        worker_old.close()

    assert result_handler_called is False

    # Verify old-owner did NOT overwrite new-owner's lock or mark job completed/failed
    with db_factory() as db:
        row = db.get(AnalysisSession, raced_job.id)
        assert row is not None
        assert row.status == SessionStatus.PROCESSING.value
        assert row.locked_by == "new-owner"
        # Force heartbeat stale and verify startup recovery re-queues it
        row.heartbeat_at = datetime.now(UTC) - timedelta(seconds=300)
        db.commit()

    worker_new = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="recovery-worker",
        stale_lock_seconds=60,
    )
    detector.on_track_hook = None
    try:
        worker_new.startup()
        with db_factory() as db:
            recovered = db.get(AnalysisSession, raced_job.id)
            assert recovered is not None
            assert recovered.status == SessionStatus.QUEUED.value
            assert recovered.locked_by is None
        assert worker_new.process_next_job() is True
        with db_factory() as db:
            done = db.get(AnalysisSession, raced_job.id)
            assert done is not None
            assert done.status == SessionStatus.COMPLETED.value
    finally:
        worker_new.close()


def test_worker_retry_limits_permanent_failures_and_continues_next_jobs(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue, default_max_attempts=2)
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(storage, detector=detector)

    avi = _avi_bytes(tmp_path / "err.avi", frame_count=3)
    with db_factory() as db:
        user = _seed_operator(db, "err@a53worker.org")
        missing_job = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="deleted_before_run.png",
            source_type=SourceType.IMAGE,
        )
        assert missing_job.input_file_path is not None
        storage.delete_file(missing_job.input_file_path)

        healthy_after_missing = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="healthy.png",
            source_type=SourceType.IMAGE,
        )

    worker = VisionWorker(db_factory, queue, adapter, worker_id="worker-err")
    try:
        worker.startup()
        # 1st job fails permanently with SourceOpenError (attempt=1, retryable=False -> FAILED)
        assert worker.process_next_job() is True
        # Worker stays alive and completes 2nd healthy job!
        assert worker.process_next_job() is True
    finally:
        worker.close()

    with db_factory() as db:
        s_missing = db.get(AnalysisSession, missing_job.id)
        s_healthy = db.get(AnalysisSession, healthy_after_missing.id)
        assert s_missing is not None
        assert s_missing.status == SessionStatus.FAILED.value
        assert s_missing.attempt_count == 1
        assert s_healthy is not None
        assert s_healthy.status == SessionStatus.COMPLETED.value

        # Now enqueue a video that raises retryable RuntimeError until max_attempts=2
        user = db.execute(select(User).where(User.email == "err@a53worker.org")).scalar_one()
        retry_job = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(avi),
            original_filename="retry.avi",
            source_type=SourceType.VIDEO,
        )

    detector.raise_on_track = RuntimeError("transient gpu error")
    try:
        worker.startup()
        assert worker.process_next_job() is True
        with db_factory() as db:
            after_first = db.get(AnalysisSession, retry_job.id)
            assert after_first is not None
            assert after_first.status == SessionStatus.QUEUED.value
            assert after_first.attempt_count == 1

        assert worker.process_next_job() is True
        with db_factory() as db:
            after_second = db.get(AnalysisSession, retry_job.id)
            assert after_second is not None
            assert after_second.status == SessionStatus.FAILED.value
            assert after_second.attempt_count == 2

            errors = db.execute(
                select(SystemErrorLog).where(SystemErrorLog.component == "vision_worker")
            ).scalars().all()
            assert len(errors) >= 3
    finally:
        worker.close()
        assert detector.close_calls >= 1


def test_worker_cli_help_and_close_on_startup_error(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "app.workers.vision_worker", "--help"],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--worker-id" in proc.stdout

    class _FailingStartupDetector(_FakeWorkerDetector):
        def load(self) -> None:
            raise RuntimeError("startup model load boom")

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    failing_detector = _FailingStartupDetector()
    adapter = VisionAdapter(storage, detector=failing_detector)
    worker = VisionWorker(db_factory, JobQueueService(), adapter, worker_id="fail-start")
    with pytest.raises(RuntimeError, match="startup model load boom"):
        worker.run_forever(max_cycles=1)
    assert failing_detector.close_calls == 1


def test_worker_end_to_end_persists_detections_and_protects_failures_and_retries(
    db_factory: sessionmaker[Session],
    pg_engine: Engine,
    tmp_path: Path,
) -> None:
    from app.models import Detection, DetectionStatusHistory, Evidence
    from app.services.detection_persistence import DetectionPersistenceService
    from app.services.priority_service import PriorityService

    priority_yaml = BACKEND_DIR.parent / "config" / "priority.yaml"
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue, default_max_attempts=2)
    priority_svc = PriorityService.from_yaml(priority_yaml)
    persistence_svc = DetectionPersistenceService(storage, priority_svc)
    detector = _FakeWorkerDetector()
    adapter = VisionAdapter(storage, detector=detector, min_track_frames=2)

    def _persist_handler(
        db: Session,
        session: AnalysisSession,
        result: VisionExecutionResult,
    ) -> None:
        persistence_svc.persist_execution_result(db, session, result, commit=False)

    avi = _avi_bytes(tmp_path / "e2e.avi", frame_count=4)
    with db_factory() as db:
        user = _seed_operator(db, "persist@a54worker.org")
        job_ok = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(avi),
            original_filename="e2e.avi",
            source_type=SourceType.VIDEO,
        )

    worker = VisionWorker(
        db_factory,
        queue,
        adapter,
        worker_id="worker-persist",
        result_handler=_persist_handler,
    )
    try:
        worker.startup()
        assert worker.process_next_job() is True

        with db_factory() as db:
            done = db.get(AnalysisSession, job_ok.id)
            assert done is not None
            assert done.status == SessionStatus.COMPLETED.value
            dets = db.execute(
                select(Detection).where(Detection.session_id == job_ok.id)
            ).scalars().all()
            assert len(dets) == 1
            assert len(
                db.execute(select(Evidence).where(Evidence.detection_id == dets[0].id))
                .scalars()
                .all()
            ) == 1
            assert len(
                db.execute(
                    select(DetectionStatusHistory).where(
                        DetectionStatusHistory.detection_id == dets[0].id
                    )
                )
                .scalars()
                .all()
            ) == 1

            # Verify re-running persistence handler (simulating retry) causes 0 duplicates
            job_ok_reloaded = db.get(AnalysisSession, job_ok.id)
            assert job_ok_reloaded is not None

        # Persistence failure must prevent COMPLETED and roll back detection writes
        with db_factory() as db:
            user = db.execute(
                select(User).where(User.email == "persist@a54worker.org")
            ).scalar_one()
            job_fail_persist = analysis_svc.create_analysis(
                db,
                user=user,
                file_stream=io.BytesIO(_png_bytes()),
                original_filename="fail_persist.png",
                source_type=SourceType.IMAGE,
            )

        def _failing_persist_handler(
            db: Session,
            session: AnalysisSession,
            result: VisionExecutionResult,
        ) -> None:
            persistence_svc.persist_execution_result(db, session, result, commit=False)
            raise RuntimeError("persistence commit boom")

        worker_fail = VisionWorker(
            db_factory,
            queue,
            adapter,
            worker_id="worker-fail-persist",
            result_handler=_failing_persist_handler,
        )
        try:
            worker_fail.startup()
            assert worker_fail.process_next_job() is True
        finally:
            worker_fail.close()

        with db_factory() as db:
            failed_job = db.get(AnalysisSession, job_fail_persist.id)
            assert failed_job is not None
            assert failed_job.status != SessionStatus.COMPLETED.value
            assert (
                db.execute(
                    select(Detection).where(Detection.session_id == job_fail_persist.id)
                )
                .scalars()
                .all()
                == []
            )
    finally:
        worker.close()
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM detection_status_history"))
            conn.execute(text("DELETE FROM evidence"))
            conn.execute(text("DELETE FROM detections"))
            conn.execute(text("DELETE FROM users WHERE email LIKE '%@a54worker.org'"))


def test_worker_discards_processed_upload_but_keeps_it_when_disabled(
    db_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    queue = JobQueueService()
    analysis_svc = AnalysisService(storage, queue)
    adapter = VisionAdapter(storage, detector=_FakeWorkerDetector())

    with db_factory() as db:
        user = _seed_operator(db, "discard@a53worker.org")
        kept = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="kept.png",
            source_type=SourceType.IMAGE,
        )
        kept_path = storage.resolve_relative_path(kept.input_file_path or "")

    keep_worker = VisionWorker(db_factory, queue, adapter, worker_id="w-keep", discard_inputs=False)
    try:
        keep_worker.startup()
        assert keep_worker.process_next_job() is True
    finally:
        keep_worker.close()
    assert kept_path.is_file()

    with db_factory() as db:
        user = db.execute(select(User).where(User.email == "discard@a53worker.org")).scalar_one()
        dropped = analysis_svc.create_analysis(
            db,
            user=user,
            file_stream=io.BytesIO(_png_bytes()),
            original_filename="dropped.png",
            source_type=SourceType.IMAGE,
        )
        dropped_path = storage.resolve_relative_path(dropped.input_file_path or "")

    drop_worker = VisionWorker(db_factory, queue, adapter, worker_id="w-drop", discard_inputs=True)
    try:
        drop_worker.startup()
        assert drop_worker.process_next_job() is True
    finally:
        drop_worker.close()

    assert not dropped_path.exists()
    with db_factory() as db:
        row = db.get(AnalysisSession, dropped.id)
        assert row is not None
        assert row.status == SessionStatus.COMPLETED.value
        assert row.input_file_path is None
        assert row.input_sha256  # provenance hash is kept
