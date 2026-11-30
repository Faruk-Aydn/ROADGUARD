"""PostgreSQL integration tests for JobQueueService (SKIP LOCKED) and AnalysisService."""

import hashlib
import io
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.security import hash_password
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.models import AnalysisSession, User
from app.models.enums import SessionStatus, SourceType, UserRole
from app.services.analysis_service import AnalysisService
from app.services.job_queue import JobQueueService
from app.services.storage_service import StorageService
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\x00" * 64
_MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64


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
def pg_session_factory(pg_engine: Engine) -> Generator[sessionmaker[Session], None, None]:
    factory = create_session_factory(pg_engine)
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM analysis_sessions"))
        conn.execute(text("DELETE FROM users WHERE email LIKE '%@a52test.org'"))


def _create_user(db: Session, email: str, role: UserRole) -> User:
    user = User(
        name=email.split("@")[0],
        email=email,
        password_hash=hash_password("TestPass123!"),
        role=role.value,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_concurrent_workers_claim_single_queued_job_once(
    pg_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    queue = JobQueueService()
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    analysis_svc = AnalysisService(storage, queue)

    with pg_session_factory() as db:
        op_user = _create_user(db, "op1@a52test.org", UserRole.OPERATOR)
        created = analysis_svc.create_analysis(
            db,
            user=op_user,
            file_stream=io.BytesIO(_PNG_BYTES),
            original_filename="cadde.png",
            source_type=SourceType.IMAGE,
        )
        assert created.status == SessionStatus.QUEUED.value
        assert created.started_at is None
        assert created.input_sha256 == hashlib.sha256(_PNG_BYTES).hexdigest()

    def _claim_in_own_session(worker_name: str) -> int | None:
        with pg_session_factory() as worker_db:
            claimed = queue.claim_next_job(worker_db, worker_name)
            return claimed.id if claimed is not None else None

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_claim_in_own_session, "worker-a")
        f2 = pool.submit(_claim_in_own_session, "worker-b")
        results = [f1.result(), f2.result()]

    claimed_ids = [r for r in results if r is not None]
    assert len(claimed_ids) == 1
    assert claimed_ids[0] == created.id
    assert results.count(None) == 1


def test_retry_limit_completed_guard_and_stale_recovery(
    pg_session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    queue = JobQueueService()
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    analysis_svc = AnalysisService(storage, queue, default_max_attempts=2)

    with pg_session_factory() as db:
        op_user = _create_user(db, "retry@a52test.org", UserRole.OPERATOR)
        job = analysis_svc.create_analysis(
            db,
            user=op_user,
            file_stream=io.BytesIO(_MP4_BYTES),
            original_filename="yol.mp4",
            source_type=SourceType.VIDEO,
        )

        # Attempt 1 fails retryably -> returns to QUEUED
        claimed1 = queue.claim_next_job(db, "w1")
        assert claimed1 is not None
        assert claimed1.attempt_count == 1
        assert queue.update_heartbeat(db, job.id, "w1", frames_processed=5, total_frames=20)
        status1 = queue.mark_failed(
            db,
            job.id,
            "w1",
            error_message="gecici hata",
            retryable=True,
        )
        assert status1 == SessionStatus.QUEUED.value

        # Attempt 2 reaches max_attempts=2 -> FAILED permanently
        claimed2 = queue.claim_next_job(db, "w1")
        assert claimed2 is not None
        assert claimed2.attempt_count == 2
        status2 = queue.mark_failed(
            db,
            job.id,
            "w1",
            error_message="ikinci hata",
            retryable=True,
        )
        assert status2 == SessionStatus.FAILED.value
        assert queue.claim_next_job(db, "w1") is None

        # Completed session can never be re-queued
        completed_job = analysis_svc.create_analysis(
            db,
            user=op_user,
            file_stream=io.BytesIO(_PNG_BYTES),
            original_filename="ok.png",
            source_type=SourceType.IMAGE,
        )
        claimed_ok = queue.claim_next_job(db, "w1")
        assert claimed_ok is not None
        assert queue.mark_completed(
            db,
            completed_job.id,
            "w1",
            frames_processed=1,
            avg_fps=25.0,
            avg_latency_ms=40.0,
        )
        refreshed_ok = db.get(AnalysisSession, completed_job.id)
        assert refreshed_ok is not None
        assert refreshed_ok.status == SessionStatus.COMPLETED.value
        with pytest.raises(AppError) as exc_enqueue:
            queue.enqueue(db, refreshed_ok)
        assert exc_enqueue.value.status_code == 409

        # Stale PROCESSING job gets recovered back to QUEUED when attempt_count < max_attempts
        stale_job = analysis_svc.create_analysis(
            db,
            user=op_user,
            file_stream=io.BytesIO(_PNG_BYTES),
            original_filename="stale.png",
            source_type=SourceType.IMAGE,
        )
        claimed_stale = queue.claim_next_job(db, "crashed-worker")
        assert claimed_stale is not None
        claimed_stale.heartbeat_at = datetime.now(UTC) - timedelta(seconds=300)
        db.commit()

        requeued, failed = queue.recover_stale_jobs(db, stale_after_seconds=60)
        assert (requeued, failed) == (1, 0)
        recovered = db.get(AnalysisSession, stale_job.id)
        assert recovered is not None
        assert recovered.status == SessionStatus.QUEUED.value
        assert recovered.locked_by is None


def test_analysis_ownership_cancellation_and_file_cleanup_on_db_error(
    pg_session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = JobQueueService()
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    analysis_svc = AnalysisService(storage, queue)

    with pg_session_factory() as db:
        op1 = _create_user(db, "owner@a52test.org", UserRole.OPERATOR)
        op2 = _create_user(db, "other@a52test.org", UserRole.OPERATOR)
        admin = _create_user(db, "admin@a52test.org", UserRole.ADMIN)

        s1 = analysis_svc.create_analysis(
            db,
            user=op1,
            file_stream=io.BytesIO(_PNG_BYTES),
            original_filename="mine.png",
            source_type=SourceType.IMAGE,
        )
        assert s1.input_file_path is not None
        stored_path = storage.resolve_relative_path(s1.input_file_path)
        assert stored_path.is_file()

        # Other operator cannot read or cancel; admin can
        with pytest.raises(AppError) as exc_forbidden:
            analysis_svc.get_analysis(db, s1.id, requesting_user=op2)
        assert exc_forbidden.value.status_code == 403

        admin_view = analysis_svc.get_analysis(db, s1.id, requesting_user=admin)
        assert admin_view.id == s1.id

        # Queued job cancels immediately
        cancelled_queued = analysis_svc.request_cancel(db, s1.id, requesting_user=op1)
        assert cancelled_queued.status == SessionStatus.CANCELLED.value
        assert cancelled_queued.cancel_requested is True

        # Processing job sets cancel_requested=True and worker honors it
        s2 = analysis_svc.create_analysis(
            db,
            user=op1,
            file_stream=io.BytesIO(_MP4_BYTES),
            original_filename="active.mp4",
            source_type=SourceType.VIDEO,
        )
        claimed = queue.claim_next_job(db, "worker-cancel")
        assert claimed is not None
        requested = analysis_svc.request_cancel(db, s2.id, requesting_user=op1)
        assert requested.status == SessionStatus.PROCESSING.value
        assert requested.cancel_requested is True
        assert queue.is_cancel_requested(db, s2.id) is True
        assert queue.mark_cancelled(db, s2.id, "worker-cancel", frames_processed=3) is True
        s2_after = analysis_svc.get_analysis(db, s2.id, requesting_user=op1)
        assert s2_after.status == SessionStatus.CANCELLED.value

        # Simulate DB failure on enqueue -> stored file must be deleted cleanly
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("simulated db commit error")

        monkeypatch.setattr(queue, "enqueue", _boom)
        with pytest.raises(RuntimeError, match="simulated db commit error"):
            analysis_svc.create_analysis(
                db,
                user=op1,
                file_stream=io.BytesIO(_PNG_BYTES),
                original_filename="orphan_guard.png",
                source_type=SourceType.IMAGE,
            )

        # Only s1 and s2 files should exist under storage/uploads
        files_on_disk = [p for p in (tmp_path / "storage" / "uploads").rglob("*") if p.is_file()]
        expected_ids = {s1.id, s2.id}
        actual_session_dirs = {int(p.parent.name.removeprefix("s")) for p in files_on_disk}
        assert actual_session_dirs == expected_ids

        # Remaining rows clean
        assert len(db.execute(select(AnalysisSession)).scalars().all()) == 2
