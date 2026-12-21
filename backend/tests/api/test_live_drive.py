"""In-vehicle live session: phone stream URL, live GPS ingest/status, per-detection location."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from roadguard_vision.pipeline.pipeline import RecordedEvent
from roadguard_vision.storage.evidence_writer import EvidenceWriter
from roadguard_vision.types import BoundingBox, DamageEvent, DamageType, SourceType
from sqlalchemy import Engine, select, text

from app.db.session import create_session_factory
from app.main import create_app
from app.models import AnalysisSession, Detection, User
from app.models.enums import SessionStatus
from app.services.detection_persistence import DetectionPersistenceService
from app.services.live_gps import record_fix
from app.services.priority_service import PriorityService
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionExecutionResult
from tests.api.test_analyses_api import (  # noqa: F401 - pytest fixtures
    PRIORITY_YAML,
    _login_client,
    _make_api_settings,
    pg_engine,
    pg_test_url,
    seeded_users,
)


@pytest.fixture
def clean_fixes(pg_engine: Engine):  # noqa: F811
    factory = create_session_factory(pg_engine)
    with factory() as db:
        db.execute(text("DELETE FROM gps_fixes"))
        db.commit()
    yield factory
    with factory() as db:
        db.execute(text("DELETE FROM gps_fixes"))
        db.commit()


def test_gps_ingest_token_status_and_disabled(
    pg_test_url: str,  # noqa: F811
    tmp_storage: Path,
    seeded_users: dict[str, User],  # noqa: F811
    clean_fixes,
) -> None:
    base = _make_api_settings(pg_test_url, tmp_storage).model_copy(
        update={"gps_ingest_token": None}
    )
    with TestClient(create_app(base)) as off:
        resp = off.get("/api/v1/gps/ingest", params={"token": "x", "lat": 41, "lon": 29})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "GPS_INGEST_DISABLED"

    settings = base.model_copy(update={"gps_ingest_token": "drive-secret"})
    with TestClient(create_app(settings)) as client:
        bad = client.get("/api/v1/gps/ingest", params={"token": "nope", "lat": 41, "lon": 29})
        assert bad.status_code == 401
        assert client.get("/api/v1/gps/status").status_code == 401  # needs login

        now = datetime.now(UTC)
        ok = client.get(
            "/api/v1/gps/ingest",
            params={
                "token": "drive-secret",
                "lat": "41.0151",
                "lon": "28.9795",
                "timestamp": int(now.timestamp()),
                "acc": "4.5",
                "spd": "13.2",
            },
        )
        assert ok.status_code == 200, ok.text
        form = client.post(
            "/api/v1/gps/ingest",
            data={"token": "drive-secret", "lat": "41.0152", "lon": "28.9796"},
        )
        assert form.status_code == 200, form.text
        assert (
            client.get(
                "/api/v1/gps/ingest", params={"token": "drive-secret", "lat": 0, "lon": 0}
            ).status_code
            == 422
        )

        _login_client(client, "op1@a55api.org", "OpOnePass123!")
        status = client.get("/api/v1/gps/status").json()
        assert status["configured"] is True
        assert status["fixes_last_minute"] == 2
        assert status["last_fix"]["latitude"] == pytest.approx(41.0152)
        assert status["age_s"] < 30


def test_live_session_with_phone_stream_url(
    pg_test_url: str,  # noqa: F811
    tmp_storage: Path,
    seeded_users: dict[str, User],  # noqa: F811
) -> None:
    with TestClient(create_app(_make_api_settings(pg_test_url, tmp_storage))) as client:
        csrf = _login_client(client, "op1@a55api.org", "OpOnePass123!")
        headers = {"X-CSRF-Token": csrf}
        bad = client.post(
            "/api/v1/analyses/live",
            json={"stream_url": "http://93.184.216.34/video"},
            headers=headers,
        )
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "INVALID_STREAM_URL"

        ok = client.post(
            "/api/v1/analyses/live",
            json={"stream_url": "http://192.168.43.1:8080/video", "confidence_threshold": 0.3},
            headers=headers,
        )
        assert ok.status_code == 202, ok.text
        assert ok.json()["source_name"] == "stream:http://192.168.43.1:8080/video"
        assert ok.json()["source_type"] == "CAMERA"


def test_camera_detections_get_live_gps_location(
    pg_engine: Engine,  # noqa: F811
    tmp_storage: Path,
    seeded_users: dict[str, User],  # noqa: F811
    clean_fixes,
) -> None:
    factory = clean_fixes
    storage = StorageService(tmp_storage, min_free_disk_bytes=0)
    persistence = DetectionPersistenceService(storage, PriorityService.from_yaml(PRIORITY_YAML))
    t0 = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)

    with factory() as db:
        record_fix(db, latitude=41.000, longitude=29.000, recorded_at=t0)
        record_fix(db, latitude=41.002, longitude=29.004, recorded_at=t0 + timedelta(seconds=2))
        # Far-off, inaccurate fix must be ignored.
        record_fix(
            db,
            latitude=40.0,
            longitude=28.0,
            recorded_at=t0 + timedelta(seconds=1),
            accuracy_m=500.0,
        )
        session_row = AnalysisSession(
            source_type=SourceType.CAMERA.value,
            source_name="stream:http://192.168.43.1:8080/video",
            confidence_threshold=0.3,
            status=SessionStatus.PROCESSING.value,
            started_by=seeded_users["op1"].id,
        )
        db.add(session_row)
        db.commit()
        db.refresh(session_row)

        ev_root = tmp_storage / "evidence" / f"s{session_row.id}"
        img = np.full((120, 160, 3), 90, dtype=np.uint8)
        events = []
        for i, offset in enumerate((1, 120)):  # second one: no GPS coverage
            key = f"s{session_row.id}-t{i}"
            events.append(
                RecordedEvent(
                    event=DamageEvent(
                        event_key=key,
                        track_id=i + 1,
                        damage_type=DamageType.POTHOLE,
                        raw_class_name="pothole",
                        confidence=0.8,
                        bbox=BoundingBox(x=10, y=10, width=60, height=50),
                        frame_width=160,
                        frame_height=120,
                        detected_at_utc=t0 + timedelta(seconds=offset),
                        source_type=SourceType.CAMERA,
                        source_name=session_row.source_name,
                    ),
                    evidence=EvidenceWriter(ev_root).write(key, img, img),
                )
            )
        result = VisionExecutionResult(
            session_id=session_row.id,
            source_type="CAMERA",
            frames_processed=10,
            frames_with_detections=2,
            total_detections=2,
            avg_fps=30.0,
            avg_inference_ms=30.0,
            avg_total_ms=31.0,
            cancelled=False,
            device="cuda:0",
            events=tuple(events),
            evidence_root=ev_root,
        )
        persistence.persist_execution_result(db, session_row, result)

        rows = {
            d.track_id: d
            for d in db.execute(
                select(Detection).where(Detection.session_id == session_row.id)
            ).scalars()
        }
        assert rows[1].latitude == pytest.approx(41.001)
        assert rows[1].longitude == pytest.approx(29.002)
        assert rows[2].latitude is None and rows[2].longitude is None


def test_live_recording_list_and_download(
    pg_test_url: str,  # noqa: F811
    tmp_storage: Path,
    seeded_users: dict[str, User],  # noqa: F811
) -> None:
    from app.services.live_recording import part_name, recordings_dir

    settings = _make_api_settings(pg_test_url, tmp_storage)
    with TestClient(create_app(settings)) as client:
        csrf = _login_client(client, "op1@a55api.org", "OpOnePass123!")
        created = client.post(
            "/api/v1/analyses/live",
            json={"stream_url": "rtsp://100.112.184.57:8080/h264_ulaw.sdp"},
            headers={"X-CSRF-Token": csrf},
        )
        assert created.status_code == 202, created.text
        sid = created.json()["id"]
        assert client.get(f"/api/v1/analyses/{sid}/recordings").json()["parts"] == []

        folder = recordings_dir(settings.resolved_storage_root)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / part_name(sid, 1)).write_bytes(b"mp4-bytes")
        (folder / f"session_{sid}_part002.partial.mp4").write_bytes(b"incomplete")

        listing = client.get(f"/api/v1/analyses/{sid}/recordings").json()
        assert [p["name"] for p in listing["parts"]] == [part_name(sid, 1)]
        video = client.get(listing["parts"][0]["url"])
        assert video.status_code == 200
        assert video.headers["content-type"] == "video/mp4"
        assert video.content == b"mp4-bytes"
        missing = client.get(f"/api/v1/analyses/{sid}/recordings/session_{sid}_part002.partial.mp4")
        assert missing.status_code == 404

    client.cookies.clear()
    with TestClient(create_app(settings)) as anon:
        assert anon.get(f"/api/v1/analyses/{sid}/recordings").status_code == 401
