"""PostgreSQL integration tests for Alembic migrations, UNIQUE keys, CHECKs, and transactions.

These tests require a dedicated disposable PostgreSQL test database (`roadguard_test`)
and NEVER fall back to SQLite or touch the development database.
"""

from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import check_database_health, create_db_engine
from app.models import Detection, DetectionStatusHistory
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _make_alembic_config(db_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    # Escape `%` so ConfigParser interpolation never breaks on URL-encoded passwords.
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return cfg


@pytest.fixture(scope="module")
def pg_test_url() -> str:
    settings = get_settings()
    try:
        url = validate_test_database_url(settings.test_database_url, settings.database_url)
    except InvalidTestDatabaseConfigError as exc:
        pytest.skip(str(exc))

    ok, err = check_database_health(url, timeout_seconds=2)
    if not ok:
        pytest.skip(
            f"PostgreSQL test database (db-test) is not running ({err}); "
            "start with: docker compose --profile test up -d db-test"
        )
    return url


@pytest.fixture(scope="module")
def migrated_pg_engine(pg_test_url: str) -> Generator[Engine, None, None]:
    cfg = _make_alembic_config(pg_test_url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")

    engine = create_db_engine(pg_test_url)
    try:
        yield engine
    finally:
        engine.dispose()


def test_alembic_creates_all_nine_tables(migrated_pg_engine: Engine) -> None:
    with migrated_pg_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
        ).scalars().all()

    assert {
        "alembic_version",
        "users",
        "model_versions",
        "analysis_sessions",
        "detections",
        "evidence",
        "detection_status_history",
        "maintenance_records",
        "app_settings",
        "system_errors",
    }.issubset(set(rows))


def test_event_key_idempotency_and_confidence_check(migrated_pg_engine: Engine) -> None:
    base_values = {
        "event_key": "s999-t1",
        "track_id": 1,
        "damage_type": "POTHOLE",
        "raw_class_name": "pothole",
        "confidence": 0.85,
        "priority_score": 72.0,
        "priority_level": "HIGH",
        "priority_breakdown": {"score": 72.0},
        "bbox_x": 10,
        "bbox_y": 20,
        "bbox_width": 50,
        "bbox_height": 40,
        "frame_width": 1280,
        "frame_height": 720,
        "detected_at": datetime.now(UTC),
        "source_type": "VIDEO",
        "source_name": "test.mp4",
        "status": "PENDING",
    }

    with Session(migrated_pg_engine) as session:
        stmt1 = pg_insert(Detection).values(**base_values).on_conflict_do_nothing(
            index_elements=["event_key"]
        )
        stmt2 = pg_insert(Detection).values(**base_values).on_conflict_do_nothing(
            index_elements=["event_key"]
        )
        session.execute(stmt1)
        session.execute(stmt2)
        session.commit()

        count = session.execute(
            text("SELECT count(*) FROM detections WHERE event_key = 's999-t1'")
        ).scalar_one()
        assert count == 1

        bad_values = {**base_values, "event_key": "s999-t2", "confidence": 1.5}
        with pytest.raises(IntegrityError):
            session.execute(pg_insert(Detection).values(**bad_values))
            session.flush()
        session.rollback()

        session.execute(text("DELETE FROM detections WHERE event_key = 's999-t1'"))
        session.commit()


def test_transaction_rolls_back_atomically_on_history_failure(
    migrated_pg_engine: Engine,
) -> None:
    with Session(migrated_pg_engine) as session:
        det = Detection(
            event_key="s999-t-tx",
            track_id=2,
            damage_type="CRACK",
            raw_class_name="longitudinal_crack",
            confidence=0.75,
            priority_score=50.0,
            priority_level="MEDIUM",
            priority_breakdown={"score": 50.0},
            bbox_x=0,
            bbox_y=0,
            bbox_width=30,
            bbox_height=20,
            frame_width=1280,
            frame_height=720,
            detected_at=datetime.now(UTC),
            source_type="VIDEO",
            source_name="tx.mp4",
            status="PENDING",
        )
        session.add(det)
        session.commit()
        det_id = det.id

    with Session(migrated_pg_engine) as session:
        with pytest.raises(IntegrityError):
            loaded = session.get(Detection, det_id)
            assert loaded is not None
            loaded.status = "PLANNED"
            session.add(
                DetectionStatusHistory(
                    detection_id=det_id,
                    entry_type="INVALID_ENTRY_TYPE",
                    old_status="PENDING",
                    new_status="PLANNED",
                )
            )
            session.commit()
        session.rollback()

    with Session(migrated_pg_engine) as session:
        persisted = session.get(Detection, det_id)
        assert persisted is not None
        assert persisted.status == "PENDING"
        session.delete(persisted)
        session.commit()
