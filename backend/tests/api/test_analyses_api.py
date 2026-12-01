"""PostgreSQL API integration tests for A5.5 analyses, detections, evidence, and worker health."""

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from roadguard_vision.pipeline.pipeline import RecordedEvent
from roadguard_vision.storage.evidence_writer import EvidenceWriter
from roadguard_vision.types import BoundingBox, DamageEvent, DamageType, SourceType
from sqlalchemy import Engine, select, text

from app.core.config import Settings, get_settings
from app.core.security import hash_password
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.main import create_app
from app.models import AnalysisSession, AppSetting, Detection, Evidence, User
from app.models.enums import SessionStatus, UserRole
from app.services.detection_persistence import DetectionPersistenceService
from app.services.priority_service import PriorityService
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionExecutionResult
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
PRIORITY_YAML = BACKEND_DIR.parent / "config" / "priority.yaml"
_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\x00" * 64
_MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64


@pytest.fixture(scope="module")
def pg_test_url() -> str:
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
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_test_url: str) -> Generator[Engine, None, None]:
    engine = create_db_engine(pg_test_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def seeded_users(pg_engine: Engine) -> Generator[dict[str, User], None, None]:
    factory = create_session_factory(pg_engine)
    with factory() as db:
        db.execute(text("DELETE FROM detection_status_history"))
        db.execute(text("DELETE FROM evidence"))
        db.execute(text("DELETE FROM detections"))
        db.execute(text("DELETE FROM analysis_sessions"))
        db.execute(text("DELETE FROM app_settings WHERE key = 'vision_worker_heartbeat'"))
        db.execute(text("DELETE FROM users WHERE email LIKE '%@a55api.org'"))
        db.commit()

        users = {
            "admin": User(
                name="API Admin",
                email="admin@a55api.org",
                password_hash=hash_password("AdminPass123!"),
                role=UserRole.ADMIN.value,
                is_active=True,
            ),
            "op1": User(
                name="Operator One",
                email="op1@a55api.org",
                password_hash=hash_password("OpOnePass123!"),
                role=UserRole.OPERATOR.value,
                is_active=True,
            ),
            "op2": User(
                name="Operator Two",
                email="op2@a55api.org",
                password_hash=hash_password("OpTwoPass123!"),
                role=UserRole.OPERATOR.value,
                is_active=True,
            ),
        }
        for u in users.values():
            db.add(u)
        db.commit()
        for u in users.values():
            db.refresh(u)

    try:
        yield users
    finally:
        with factory() as db:
            db.execute(text("DELETE FROM detection_status_history"))
            db.execute(text("DELETE FROM evidence"))
            db.execute(text("DELETE FROM detections"))
            db.execute(text("DELETE FROM analysis_sessions"))
            db.execute(text("DELETE FROM app_settings WHERE key = 'vision_worker_heartbeat'"))
            db.execute(text("DELETE FROM users WHERE email LIKE '%@a55api.org'"))
            db.commit()


def _make_api_settings(pg_test_url: str, tmp_storage: Path) -> Settings:
    return Settings(
        environment="test",
        database_url=pg_test_url,
        test_database_url=pg_test_url,
        storage_root=str(tmp_storage),
        max_image_upload_mb=1,
        max_video_upload_mb=5,
        min_free_disk_mb=0,
        max_pending_jobs_per_user=2,
    )


def _login_client(client: TestClient, email: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    csrf = resp.cookies.get("roadguard_csrf")
    assert csrf
    return csrf


def test_auth_csrf_upload_validation_quota_and_isolation(
    pg_test_url: str,
    tmp_storage: Path,
    seeded_users: dict[str, User],
) -> None:
    app = create_app(_make_api_settings(pg_test_url, tmp_storage))
    with TestClient(app) as client:
        # 1. Unauthenticated requests rejected
        assert (
            client.post(
                "/api/v1/analyses",
                data={"source_type": "IMAGE"},
                files={"file": ("a.png", _PNG_BYTES, "image/png")},
            ).status_code
            == 401
        )
        assert client.get("/api/v1/analyses").status_code == 401
        assert client.get("/api/v1/evidence/1/annotated").status_code == 401

        # 2. Login as op1; missing CSRF rejected with 403
        csrf_op1 = _login_client(client, "op1@a55api.org", "OpOnePass123!")
        no_csrf = client.post(
            "/api/v1/analyses",
            data={"source_type": "IMAGE"},
            files={"file": ("a.png", _PNG_BYTES, "image/png")},
        )
        assert no_csrf.status_code == 403
        assert no_csrf.json()["error"]["code"] == "CSRF_INVALID"

        headers_op1 = {"X-CSRF-Token": csrf_op1}

        # 3. Invalid extension / spoofed magic bytes / oversized file rejected
        bad_ext = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "IMAGE"},
            files={"file": ("shell.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        bad_magic = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "IMAGE"},
            files={"file": ("spoof.png", b"plain-text-content", "image/png")},
        )
        assert bad_magic.status_code == 415

        too_big = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "IMAGE"},
            files={"file": ("huge.png", _PNG_BYTES + b"\x00" * (1_100_000), "image/png")},
        )
        assert too_big.status_code == 413

        # 4. Valid IMAGE and VIDEO uploads accepted (202), per-user quota enforced (max=2)
        up_img = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "IMAGE", "confidence_threshold": "0.4"},
            files={"file": ("cukur.png", _PNG_BYTES, "image/png")},
        )
        assert up_img.status_code == 202
        img_data = up_img.json()
        assert img_data["status"] == "QUEUED"
        assert img_data["source_type"] == "IMAGE"
        assert "input_file_path" not in img_data
        img_id = img_data["session_id"]

        up_vid = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "VIDEO"},
            files={"file": ("cadde.mp4", _MP4_BYTES, "video/mp4")},
        )
        assert up_vid.status_code == 202
        vid_id = up_vid.json()["session_id"]

        # Quota reached on 3rd active job
        quota_resp = client.post(
            "/api/v1/analyses",
            headers=headers_op1,
            data={"source_type": "IMAGE"},
            files={"file": ("third.png", _PNG_BYTES, "image/png")},
        )
        assert quota_resp.status_code == 429

        # 5. Status & non-fabricated progress for VIDEO (total_frames unknown -> None)
        vid_status = client.get(f"/api/v1/analyses/{vid_id}").json()
        assert vid_status["progress_percent"] is None
        assert vid_status["cancellable"] is True
        assert "input_file_path" not in vid_status

        # 6. Cancel queued job & 409 on re-cancel
        cancel_resp = client.post(f"/api/v1/analyses/{vid_id}/cancel", headers=headers_op1)
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "CANCELLED"
        assert (
            client.post(f"/api/v1/analyses/{vid_id}/cancel", headers=headers_op1).status_code == 409
        )

        # 7. Pagination & filter on history for op1
        page1 = client.get("/api/v1/analyses?limit=1&offset=0").json()
        assert page1["total"] == 2
        assert len(page1["items"]) == 1
        cancelled_only = client.get("/api/v1/analyses?status=CANCELLED").json()
        assert cancelled_only["total"] == 1
        assert cancelled_only["items"][0]["id"] == vid_id

        # 8. Switch to op2 -> cannot see or cancel op1's session (403)
        csrf_op2 = _login_client(client, "op2@a55api.org", "OpTwoPass123!")
        assert client.get("/api/v1/analyses").json()["total"] == 0
        assert client.get(f"/api/v1/analyses/{img_id}").status_code == 403
        assert (
            client.post(
                f"/api/v1/analyses/{img_id}/cancel",
                headers={"X-CSRF-Token": csrf_op2},
            ).status_code
            == 403
        )

        # 9. Switch to ADMIN -> sees all sessions
        _login_client(client, "admin@a55api.org", "AdminPass123!")
        admin_list = client.get("/api/v1/analyses").json()
        assert admin_list["total"] == 2
        assert client.get(f"/api/v1/analyses/{img_id}").status_code == 200


def test_results_detection_detail_evidence_streaming_and_worker_health(
    pg_engine: Engine,
    pg_test_url: str,
    tmp_storage: Path,
    seeded_users: dict[str, User],
) -> None:
    storage = StorageService(tmp_storage, min_free_disk_bytes=0)
    priority = PriorityService.from_yaml(PRIORITY_YAML)
    persistence = DetectionPersistenceService(storage, priority)
    factory = create_session_factory(pg_engine)

    with factory() as db:
        session_row = AnalysisSession(
            source_type=SourceType.IMAGE.value,
            source_name="showcase.jpg",
            confidence_threshold=0.35,
            status=SessionStatus.PROCESSING.value,
            frames_processed=1,
            total_frames=1,
            started_by=seeded_users["op1"].id,
        )
        db.add(session_row)
        db.commit()
        db.refresh(session_row)

        ev_root = tmp_storage / "evidence" / f"s{session_row.id}"
        raw_img = np.full((120, 160, 3), 100, dtype=np.uint8)
        ann_img = raw_img.copy()
        cv2.rectangle(ann_img, (10, 10), (70, 60), (0, 0, 220), 2)
        ev_paths = EvidenceWriter(ev_root).write(f"s{session_row.id}-f0-d0", raw_img, ann_img)

        event = DamageEvent(
            event_key=f"s{session_row.id}-f0-d0",
            track_id=None,
            damage_type=DamageType.POTHOLE,
            raw_class_name="pothole",
            confidence=0.91,
            bbox=BoundingBox(x=10, y=10, width=60, height=50),
            frame_width=160,
            frame_height=120,
            detected_at_utc=datetime.now(UTC),
            source_type=SourceType.IMAGE,
            source_name="showcase.jpg",
        )
        exec_res = VisionExecutionResult(
            session_id=session_row.id,
            source_type="IMAGE",
            frames_processed=1,
            frames_with_detections=1,
            total_detections=1,
            avg_fps=14.0,
            avg_inference_ms=70.0,
            avg_total_ms=71.0,
            cancelled=False,
            device="cuda:0",
            events=(RecordedEvent(event=event, evidence=ev_paths),),
            evidence_root=ev_root,
        )
        persisted = persistence.persist_execution_result(db, session_row, exec_res, commit=False)
        session_row.status = SessionStatus.COMPLETED.value
        session_row.ended_at = datetime.now(UTC)
        db.commit()

        det_id = persisted.detection_ids[0]
        ev_id = db.execute(
            select(Evidence.id).where(Evidence.detection_id == det_id)
        ).scalar_one()

        # Also create an evidence row pointing to traversal/missing path to test guards
        det2 = Detection(
            event_key=f"s{session_row.id}-missing-ev",
            session_id=session_row.id,
            track_id=None,
            damage_type="CRACK",
            raw_class_name="longitudinal_crack",
            confidence=0.7,
            priority_score=40.0,
            priority_level="MEDIUM",
            priority_breakdown={"score": 40.0},
            bbox_x=0,
            bbox_y=0,
            bbox_width=20,
            bbox_height=10,
            frame_width=160,
            frame_height=120,
            detected_at=datetime.now(UTC),
            source_type="IMAGE",
            source_name="showcase.jpg",
            status="PENDING",
        )
        db.add(det2)
        db.flush()
        bad_ev = Evidence(
            detection_id=det2.id,
            original_image_path="../outside.jpg",
            annotated_image_path=f"evidence/s{session_row.id}/missing.jpg",
            thumbnail_path=ev_paths.thumbnail_rel_path,
        )
        db.add(bad_ev)
        db.commit()
        bad_ev_id = bad_ev.id

    app = create_app(_make_api_settings(pg_test_url, tmp_storage))
    with TestClient(app) as client:
        # Worker health: offline when no heartbeat setting exists
        health_offline = client.get("/api/v1/system/health").json()
        assert health_offline["worker"]["status"] == "offline"
        assert health_offline["worker"]["active"] is False

        # Publish fresh heartbeat -> worker online
        with factory() as db:
            db.add(
                AppSetting(
                    key="vision_worker_heartbeat",
                    value={
                        "worker_id": "test-worker",
                        "last_heartbeat_utc": datetime.now(UTC).isoformat(),
                    },
                )
            )
            db.commit()
        health_online = client.get("/api/v1/system/health").json()
        assert health_online["worker"]["status"] == "online"
        assert health_online["worker"]["active"] is True

        # Expired heartbeat -> worker stale
        with factory() as db:
            hb = db.get(AppSetting, "vision_worker_heartbeat")
            assert hb is not None
            hb.value = {
                "worker_id": "test-worker",
                "last_heartbeat_utc": (datetime.now(UTC) - timedelta(seconds=600)).isoformat(),
            }
            db.commit()
        health_stale = client.get("/api/v1/system/health").json()
        assert health_stale["worker"]["status"] == "stale"
        assert health_stale["worker"]["active"] is False

        # Op2 cannot read op1's results, detection detail, or evidence
        _login_client(client, "op2@a55api.org", "OpTwoPass123!")
        assert client.get(f"/api/v1/analyses/{session_row.id}/results").status_code == 403
        assert client.get(f"/api/v1/detections/{det_id}").status_code == 403
        assert client.get(f"/api/v1/evidence/{ev_id}/annotated").status_code == 403

        # Op1 accesses results, detection detail, and all 3 evidence variants
        _login_client(client, "op1@a55api.org", "OpOnePass123!")
        results_resp = client.get(f"/api/v1/analyses/{session_row.id}/results")
        assert results_resp.status_code == 200
        results_json = results_resp.json()
        assert results_json["by_damage_type"]["POTHOLE"] == 1
        assert results_json["items"][0]["evidence"]["annotated_url"] == (
            f"/api/v1/evidence/{ev_id}/annotated"
        )

        det_resp = client.get(f"/api/v1/detections/{det_id}")
        assert det_resp.status_code == 200
        det_json = det_resp.json()
        assert det_json["priority_breakdown"]["confidence_excluded"] is True
        assert len(det_json["status_history"]) == 1

        for variant in ("original", "annotated", "thumbnail"):
            ev_img_resp = client.get(f"/api/v1/evidence/{ev_id}/{variant}")
            assert ev_img_resp.status_code == 200
            assert ev_img_resp.headers["content-type"].startswith("image/jpeg")
            assert ev_img_resp.headers["cache-control"] == "private, no-store"
            assert ev_img_resp.headers["x-content-type-options"] == "nosniff"
            assert len(ev_img_resp.content) > 100

        # Missing evidence row, missing file on disk, and path traversal guards
        assert client.get("/api/v1/evidence/999999/annotated").status_code == 404
        assert client.get(f"/api/v1/evidence/{bad_ev_id}/original").status_code == 400
        assert client.get(f"/api/v1/evidence/{bad_ev_id}/annotated").status_code == 404
