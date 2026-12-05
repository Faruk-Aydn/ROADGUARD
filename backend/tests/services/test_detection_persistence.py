"""PostgreSQL integration tests for DetectionPersistenceService, Evidence, and Idempotency."""

import logging
from collections.abc import Generator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from roadguard_vision.pipeline.pipeline import RecordedEvent
from roadguard_vision.storage.evidence_writer import EvidencePaths, EvidenceWriter
from roadguard_vision.types import BoundingBox, DamageEvent, DamageType, SourceType
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.errors import AppError
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.models import AnalysisSession, Detection, DetectionStatusHistory, Evidence
from app.models.enums import DetectionStatus, SessionStatus, StatusHistoryEntryType
from app.services.detection_persistence import DetectionPersistenceService
from app.services.priority_service import PriorityService
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionExecutionResult
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
PRIORITY_YAML = BACKEND_DIR.parent / "config" / "priority.yaml"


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
def pg_factory(pg_engine: Engine) -> Generator[sessionmaker[Session], None, None]:
    factory = create_session_factory(pg_engine)
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM detection_status_history"))
        conn.execute(text("DELETE FROM evidence"))
        conn.execute(text("DELETE FROM detections"))
        conn.execute(text("DELETE FROM analysis_sessions"))


def _make_evidence(root: Path, event_key: str) -> EvidencePaths:
    img = np.full((120, 160, 3), 90, dtype=np.uint8)
    ann = img.copy()
    cv2.rectangle(ann, (10, 10), (80, 60), (0, 0, 220), 2)
    return EvidenceWriter(root).write(event_key, img, ann)


def _create_session(db: Session, source_type: str, source_name: str) -> AnalysisSession:
    session = AnalysisSession(
        source_type=source_type,
        source_name=source_name,
        confidence_threshold=0.35,
        status=SessionStatus.PROCESSING.value,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def _make_recorded_event(
    evidence_root: Path,
    *,
    event_key: str,
    track_id: int | None,
    source_type: SourceType,
    damage_type: DamageType = DamageType.POTHOLE,
    raw_class_name: str = "pothole",
    bbox: BoundingBox | None = None,
    write_files: bool = True,
) -> RecordedEvent:
    ev_paths = (
        _make_evidence(evidence_root, event_key)
        if write_files
        else EvidencePaths(
            original_rel_path=f"2026-11-30/{event_key}_original.jpg",
            annotated_rel_path=f"2026-11-30/{event_key}_annotated.jpg",
            thumbnail_rel_path=f"2026-11-30/{event_key}_thumb.jpg",
        )
    )
    event = DamageEvent(
        event_key=event_key,
        track_id=track_id,
        damage_type=damage_type,
        raw_class_name=raw_class_name,
        confidence=0.84,
        bbox=bbox or BoundingBox(x=12, y=18, width=80, height=60),
        frame_width=1280,
        frame_height=720,
        detected_at_utc=datetime.now(UTC),
        source_type=source_type,
        source_name="road_sample",
        video_position_ms=None if source_type == SourceType.IMAGE else 500,
    )
    return RecordedEvent(event=event, evidence=ev_paths)


def _exec_result(
    session: AnalysisSession,
    evidence_root: Path,
    events: tuple[RecordedEvent, ...],
) -> VisionExecutionResult:
    return VisionExecutionResult(
        session_id=session.id,
        source_type=session.source_type,
        frames_processed=1 if session.source_type == "IMAGE" else 5,
        frames_with_detections=1,
        total_detections=len(events),
        avg_fps=18.5,
        avg_inference_ms=42.0,
        avg_total_ms=54.0,
        cancelled=False,
        device="cpu",
        events=events,
        evidence_root=evidence_root,
    )


def test_persists_image_video_demo_batches_with_evidence_and_history(
    pg_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    priority = PriorityService.from_yaml(PRIORITY_YAML)
    persistence = DetectionPersistenceService(storage, priority, batch_size=2)

    with pg_factory() as db:
        img_sess = _create_session(db, "IMAGE", "img.png")
        img_ev_root = storage.storage_root / "evidence" / f"s{img_sess.id}"
        img_events = (
            _make_recorded_event(
                img_ev_root,
                event_key=f"s{img_sess.id}-f0-d0",
                track_id=None,
                source_type=SourceType.IMAGE,
            ),
            _make_recorded_event(
                img_ev_root,
                event_key=f"s{img_sess.id}-f0-d1",
                track_id=None,
                source_type=SourceType.IMAGE,
                damage_type=DamageType.CRACK,
                raw_class_name="alligator_crack",
            ),
            _make_recorded_event(
                img_ev_root,
                event_key=f"s{img_sess.id}-f0-d2",
                track_id=None,
                source_type=SourceType.IMAGE,
                damage_type=DamageType.CRACK,
                raw_class_name="longitudinal_crack",
            ),
        )
        res_img = persistence.persist_execution_result(
            db,
            img_sess,
            _exec_result(img_sess, img_ev_root, img_events),
        )
        assert res_img.inserted_count == 3
        assert res_img.duplicate_count == 0
        assert len(res_img.detection_ids) == 3
        # Detections carry the user-facing upload name, not the storage file name.
        names = (
            db.execute(select(Detection.source_name).where(Detection.session_id == img_sess.id))
            .scalars()
            .all()
        )
        assert set(names) == {"img.png"}

        vid_sess = _create_session(db, "VIDEO", "vid.avi")
        vid_ev_root = storage.storage_root / "evidence" / f"s{vid_sess.id}"
        vid_event = _make_recorded_event(
            vid_ev_root,
            event_key=f"s{vid_sess.id}-t4",
            track_id=4,
            source_type=SourceType.VIDEO,
        )
        res_vid = persistence.persist_execution_result(
            db,
            vid_sess,
            _exec_result(vid_sess, vid_ev_root, (vid_event,)),
        )
        assert res_vid.inserted_count == 1

        demo_sess = _create_session(db, "DEMO", "demo.mp4")
        demo_ev_root = storage.storage_root / "evidence" / f"s{demo_sess.id}"
        demo_event = _make_recorded_event(
            demo_ev_root,
            event_key=f"s{demo_sess.id}-t1",
            track_id=1,
            source_type=SourceType.DEMO,
        )
        res_demo = persistence.persist_execution_result(
            db,
            demo_sess,
            _exec_result(demo_sess, demo_ev_root, (demo_event,)),
        )
        assert res_demo.inserted_count == 1

        # Verify NULL track_id, priority_breakdown, Evidence POSIX paths & DetectionStatusHistory
        first_det = db.get(Detection, res_img.detection_ids[0])
        assert first_det is not None
        assert first_det.session_id == img_sess.id
        assert first_det.track_id is None
        assert first_det.priority_breakdown["confidence_excluded"] is True

        ev_row = db.execute(
            select(Evidence).where(Evidence.detection_id == first_det.id)
        ).scalar_one()
        assert ev_row.original_image_path.startswith(f"evidence/s{img_sess.id}/")
        assert "\\" not in ev_row.annotated_image_path
        assert storage.resolve_relative_path(ev_row.thumbnail_path).is_file()

        hist_rows = (
            db.execute(
                select(DetectionStatusHistory).where(
                    DetectionStatusHistory.detection_id == first_det.id
                )
            )
            .scalars()
            .all()
        )
        assert len(hist_rows) == 1
        assert hist_rows[0].entry_type == StatusHistoryEntryType.STATUS_CHANGE.value
        assert hist_rows[0].old_status is None
        assert hist_rows[0].new_status == DetectionStatus.PENDING.value
        assert hist_rows[0].changed_by is None


def test_idempotency_prevents_duplicates_and_warns_on_payload_mismatch(
    pg_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    priority = PriorityService.from_yaml(PRIORITY_YAML)
    persistence = DetectionPersistenceService(storage, priority)

    with pg_factory() as db:
        sess = _create_session(db, "VIDEO", "dup.avi")
        ev_root = storage.storage_root / "evidence" / f"s{sess.id}"
        rec1 = _make_recorded_event(
            ev_root,
            event_key=f"s{sess.id}-t10",
            track_id=10,
            source_type=SourceType.VIDEO,
        )
        rec2 = _make_recorded_event(
            ev_root,
            event_key=f"s{sess.id}-t11",
            track_id=11,
            source_type=SourceType.VIDEO,
        )

        # First batch inserts both
        first = persistence.persist_execution_result(
            db,
            sess,
            _exec_result(sess, ev_root, (rec1, rec2)),
        )
        assert first.inserted_count == 2

        # Replay identical batch -> 0 new detections, 0 extra evidence/history rows
        replay = persistence.persist_execution_result(
            db,
            sess,
            _exec_result(sess, ev_root, (rec1, rec2)),
        )
        assert replay.inserted_count == 0
        assert replay.duplicate_count == 2
        assert replay.mismatched_duplicate_count == 0

        # Same event_key with differing payload -> logs warning and ignores overwrite
        import app.services.detection_persistence as dp_mod

        captured_warnings: list[str] = []

        class _WarnCaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured_warnings.append(record.getMessage())

        warn_handler = _WarnCaptureHandler(level=logging.WARNING)
        dp_mod.logger.addHandler(warn_handler)
        try:
            conflicting = _make_recorded_event(
                ev_root,
                event_key=f"s{sess.id}-t10",
                track_id=10,
                source_type=SourceType.VIDEO,
                damage_type=DamageType.CRACK,
                raw_class_name="transverse_crack",
                bbox=BoundingBox(x=50, y=50, width=90, height=25),
            )
            mismatch_res = persistence.persist_execution_result(
                db,
                sess,
                _exec_result(sess, ev_root, (conflicting,)),
            )
            assert mismatch_res.inserted_count == 0
            assert mismatch_res.duplicate_count == 1
            assert mismatch_res.mismatched_duplicate_count == 1
            assert any("differing payload" in msg for msg in captured_warnings)
        finally:
            dp_mod.logger.removeHandler(warn_handler)

        assert len(db.execute(select(Detection)).scalars().all()) == 2
        assert len(db.execute(select(Evidence)).scalars().all()) == 2
        assert len(db.execute(select(DetectionStatusHistory)).scalars().all()) == 2


def test_evidence_validation_and_safe_cleanup_on_transaction_failure(
    pg_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    priority = PriorityService.from_yaml(PRIORITY_YAML)
    persistence = DetectionPersistenceService(storage, priority)

    with pg_factory() as db:
        sess = _create_session(db, "IMAGE", "err.png")
        ev_root = storage.storage_root / "evidence" / f"s{sess.id}"

        # Commit one valid detection first whose files MUST remain protected
        committed_ev = _make_recorded_event(
            ev_root,
            event_key=f"s{sess.id}-f0-d0",
            track_id=None,
            source_type=SourceType.IMAGE,
        )
        persistence.persist_execution_result(
            db,
            sess,
            _exec_result(sess, ev_root, (committed_ev,)),
        )
        protected_ann = (
            ev_root / committed_ev.evidence.annotated_rel_path  # type: ignore[union-attr]
        ).resolve()
        assert protected_ann.is_file()

        # Traversal evidence path rejected
        bad_traversal = RecordedEvent(
            event=committed_ev.event,
            evidence=EvidencePaths(
                original_rel_path="../escape.jpg",
                annotated_rel_path="a.jpg",
                thumbnail_rel_path="t.jpg",
            ),
        )
        with pytest.raises(AppError) as exc_trav:
            persistence.persist_execution_result(
                db,
                sess,
                _exec_result(sess, ev_root, (bad_traversal,)),
            )
        assert exc_trav.value.code == "INVALID_STORAGE_PATH"

        # Missing evidence file rejected
        missing_rec = _make_recorded_event(
            ev_root,
            event_key=f"s{sess.id}-f0-missing",
            track_id=None,
            source_type=SourceType.IMAGE,
            write_files=False,
        )
        with pytest.raises(AppError) as exc_miss:
            persistence.persist_execution_result(
                db,
                sess,
                _exec_result(sess, ev_root, (missing_rec,)),
            )
        assert exc_miss.value.code == "MISSING_EVIDENCE_FILE"

        # Batch: 1st event has real new files, 2nd event is missing files -> rollback must delete
        # 1st event's new files while NEVER touching already-committed detection's files!
        uncommitted_new = _make_recorded_event(
            ev_root,
            event_key=f"s{sess.id}-f0-d99",
            track_id=None,
            source_type=SourceType.IMAGE,
        )
        orphan_file = (
            ev_root / uncommitted_new.evidence.original_rel_path  # type: ignore[union-attr]
        ).resolve()
        assert orphan_file.is_file()

        with pytest.raises(AppError):
            persistence.persist_execution_result(
                db,
                sess,
                _exec_result(sess, ev_root, (uncommitted_new, missing_rec)),
            )

        assert not orphan_file.exists()
        assert protected_ann.is_file()
        assert len(db.execute(select(Detection)).scalars().all()) == 1


def test_session_location_fallback_and_recurrence_across_sessions(
    pg_factory: sessionmaker[Session],
    tmp_storage: Path,
) -> None:
    storage = StorageService(tmp_storage)
    persistence = DetectionPersistenceService(storage, PriorityService.from_yaml(PRIORITY_YAML))
    evidence_root = tmp_storage / "evidence" / "geo"

    with pg_factory() as db:
        first = _create_session(db, "IMAGE", "first.jpg")
        first.latitude, first.longitude, first.location_source = 39.92077, 32.85411, "MANUAL"
        db.commit()
        ev1 = _make_recorded_event(
            evidence_root, event_key="geo-first", track_id=None, source_type=SourceType.IMAGE
        )
        persistence.persist_execution_result(db, first, _exec_result(first, evidence_root, (ev1,)))

        det1 = db.execute(select(Detection).where(Detection.event_key == "geo-first")).scalar_one()
        assert (det1.latitude, det1.longitude) == pytest.approx((39.92077, 32.85411))
        assert det1.priority_breakdown["components"]["recurrence"]["value"] == 0.0

        # ~5 m away in a different session -> counts as a recurrence.
        second = _create_session(db, "IMAGE", "second.jpg")
        second.latitude, second.longitude, second.location_source = 39.92081, 32.85413, "EXIF"
        db.commit()
        ev2 = _make_recorded_event(
            evidence_root, event_key="geo-second", track_id=None, source_type=SourceType.IMAGE
        )
        persistence.persist_execution_result(
            db, second, _exec_result(second, evidence_root, (ev2,))
        )
        det2 = db.execute(select(Detection).where(Detection.event_key == "geo-second")).scalar_one()
        assert det2.priority_breakdown["components"]["recurrence"]["value"] == pytest.approx(0.2)
        assert "recurrence" not in det2.priority_breakdown["missing_components"]

        # No location at all -> recurrence stays a missing component, coordinates stay NULL.
        third = _create_session(db, "IMAGE", "third.jpg")
        ev3 = _make_recorded_event(
            evidence_root, event_key="geo-third", track_id=None, source_type=SourceType.IMAGE
        )
        persistence.persist_execution_result(db, third, _exec_result(third, evidence_root, (ev3,)))
        det3 = db.execute(select(Detection).where(Detection.event_key == "geo-third")).scalar_one()
        assert det3.latitude is None and det3.longitude is None
        assert "recurrence" in det3.priority_breakdown["missing_components"]


def test_video_detections_take_position_from_gpx_track(
    pg_factory: sessionmaker[Session],
    tmp_storage: Path,
) -> None:
    storage = StorageService(tmp_storage)
    persistence = DetectionPersistenceService(storage, PriorityService.from_yaml(PRIORITY_YAML))
    evidence_root = tmp_storage / "evidence" / "gpx"

    with pg_factory() as db:
        session = _create_session(db, "VIDEO", "drive.mp4")
        session.gps_track = [[0.0, 39.9200, 32.8540], [10.0, 39.9210, 32.8540]]
        session.latitude, session.longitude, session.location_source = 39.92, 32.854, "GPX"
        db.commit()

        on_track = _make_recorded_event(
            evidence_root, event_key="gpx-on", track_id=1, source_type=SourceType.VIDEO
        )
        on_track = RecordedEvent(
            event=replace(on_track.event, video_position_ms=5000), evidence=on_track.evidence
        )
        off_track = _make_recorded_event(
            evidence_root, event_key="gpx-off", track_id=2, source_type=SourceType.VIDEO
        )
        off_track = RecordedEvent(
            event=replace(off_track.event, video_position_ms=60_000), evidence=off_track.evidence
        )
        persistence.persist_execution_result(
            db, session, _exec_result(session, evidence_root, (on_track, off_track))
        )

        on_row = db.execute(select(Detection).where(Detection.event_key == "gpx-on")).scalar_one()
        off_row = db.execute(select(Detection).where(Detection.event_key == "gpx-off")).scalar_one()
        assert (on_row.latitude, on_row.longitude) == pytest.approx((39.9205, 32.854))
        assert off_row.latitude is None and off_row.longitude is None
