"""PostgreSQL integration tests for detection management, dashboard, and map endpoints (A7)."""

import csv
import re
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from app.core.config import Settings, get_settings
from app.core.security import hash_password
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.main import create_app
from app.models import AnalysisSession, Detection, User
from app.models.enums import SessionStatus, UserRole
from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

BACKEND_DIR = Path(__file__).resolve().parents[2]
EMAIL_DOMAIN = "@a7mgmt.org"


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


def _wipe(engine: Engine) -> None:
    factory = create_session_factory(engine)
    with factory() as db:
        for table in ("detection_status_history", "evidence", "detections", "analysis_sessions"):
            db.execute(text(f"DELETE FROM {table}"))
        db.execute(text(f"DELETE FROM users WHERE email LIKE '%{EMAIL_DOMAIN}'"))
        db.commit()


def _detection(session_id: int | None, idx: int, **overrides: object) -> Detection:
    values: dict[str, object] = {
        "event_key": f"a7-{session_id}-{idx}",
        "session_id": session_id,
        "track_id": idx,
        "damage_type": "CRACK",
        "raw_class_name": "longitudinal_crack",
        "confidence": 0.6,
        "priority_score": 50.0,
        "priority_level": "MEDIUM",
        "priority_breakdown": {"components": {}},
        "bbox_x": 1,
        "bbox_y": 1,
        "bbox_width": 10,
        "bbox_height": 10,
        "frame_width": 100,
        "frame_height": 100,
        "detected_at": datetime(2026, 11, 20, 10, 0, tzinfo=UTC) + timedelta(days=idx),
        "source_type": "VIDEO",
        "source_name": f"yol_{idx}.mp4",
        "status": "PENDING",
    }
    values.update(overrides)
    return Detection(**values)


@pytest.fixture
def world(pg_engine: Engine) -> Generator[dict[str, int], None, None]:
    _wipe(pg_engine)
    factory = create_session_factory(pg_engine)
    with factory() as db:
        admin = User(
            name="A7 Admin",
            email=f"admin{EMAIL_DOMAIN}",
            password_hash=hash_password("AdminPass123!"),
            role=UserRole.ADMIN.value,
            is_active=True,
        )
        op1 = User(
            name="A7 Op1",
            email=f"op1{EMAIL_DOMAIN}",
            password_hash=hash_password("OpOnePass123!"),
            role=UserRole.OPERATOR.value,
            is_active=True,
        )
        op2 = User(
            name="A7 Op2",
            email=f"op2{EMAIL_DOMAIN}",
            password_hash=hash_password("OpTwoPass123!"),
            role=UserRole.OPERATOR.value,
            is_active=True,
        )
        db.add_all([admin, op1, op2])
        db.flush()
        s1 = AnalysisSession(
            source_type="VIDEO",
            source_name="op1.mp4",
            confidence_threshold=0.35,
            status=SessionStatus.COMPLETED.value,
            started_by=op1.id,
        )
        s2 = AnalysisSession(
            source_type="VIDEO",
            source_name="op2.mp4",
            confidence_threshold=0.35,
            status=SessionStatus.COMPLETED.value,
            started_by=op2.id,
        )
        db.add_all([s1, s2])
        db.flush()
        db.add_all(
            [
                _detection(
                    s1.id,
                    0,
                    damage_type="POTHOLE",
                    raw_class_name="pothole",
                    priority_level="CRITICAL",
                    priority_score=91.0,
                    confidence=0.9,
                    latitude=39.92,
                    longitude=32.85,
                    source_name="=HYPERLINK(evil)",
                ),
                _detection(s1.id, 1, status="COMPLETED"),
                _detection(s1.id, 2, priority_level="LOW", priority_score=10.0, confidence=0.4),
                _detection(s2.id, 3, latitude=41.0, longitude=29.0),
            ]
        )
        db.commit()
        ids = {"s1": s1.id, "s2": s2.id}
    try:
        yield ids
    finally:
        _wipe(pg_engine)


@pytest.fixture
def api(pg_test_url: str, tmp_storage: Path) -> Generator[TestClient, None, None]:
    settings = Settings(
        environment="test",
        database_url=pg_test_url,
        test_database_url=pg_test_url,
        storage_root=str(tmp_storage),
    )
    with TestClient(create_app(settings)) as client:
        yield client


def _login(client: TestClient, who: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login", json={"email": f"{who}{EMAIL_DOMAIN}", "password": password}
    )
    assert resp.status_code == 200
    return {"X-CSRF-Token": resp.cookies.get("roadguard_csrf") or ""}


def test_list_is_role_scoped_filtered_sorted_and_paginated(
    api: TestClient, world: dict[str, int]
) -> None:
    assert api.get("/api/v1/detections").status_code == 401

    _login(api, "op1", "OpOnePass123!")
    resp = api.get("/api/v1/detections")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert all(item["session_id"] == world["s1"] for item in body["items"])

    by_prio = api.get("/api/v1/detections", params={"sort_by": "priority_score"}).json()
    assert by_prio["items"][0]["damage_type"] == "POTHOLE"
    assert by_prio["items"][0]["latitude"] == pytest.approx(39.92)

    assert api.get("/api/v1/detections", params={"damage_type": "POTHOLE"}).json()["total"] == 1
    assert api.get("/api/v1/detections", params={"status": "COMPLETED"}).json()["total"] == 1
    assert api.get("/api/v1/detections", params={"min_confidence": 0.5}).json()["total"] == 2
    assert api.get("/api/v1/detections", params={"has_gps": "false"}).json()["total"] == 2
    assert api.get("/api/v1/detections", params={"q": "yol_2"}).json()["total"] == 1
    assert api.get("/api/v1/detections", params={"q": "%"}).json()["total"] == 0

    page = api.get("/api/v1/detections", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 3 and len(page["items"]) == 1

    bad_range = api.get(
        "/api/v1/detections",
        params={"date_from": "2026-12-01T00:00:00Z", "date_to": "2026-11-01T00:00:00Z"},
    )
    assert bad_range.status_code == 422

    _login(api, "admin", "AdminPass123!")
    assert api.get("/api/v1/detections").json()["total"] == 4


def test_status_change_writes_history_and_enforces_access(
    api: TestClient, world: dict[str, int]
) -> None:
    headers = _login(api, "op1", "OpOnePass123!")
    own = api.get("/api/v1/detections", params={"damage_type": "POTHOLE"}).json()["items"][0]

    no_csrf = api.patch(f"/api/v1/detections/{own['id']}/status", json={"status": "PLANNED"})
    assert no_csrf.status_code == 403

    resp = api.patch(
        f"/api/v1/detections/{own['id']}/status",
        json={"status": "PLANNED", "description": "Ekip atandı"},
        headers=headers,
    )
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["status"] == "PLANNED"
    last = detail["status_history"][-1]
    assert (last["old_status"], last["new_status"], last["description"]) == (
        "PENDING",
        "PLANNED",
        "Ekip atandı",
    )

    same = api.patch(
        f"/api/v1/detections/{own['id']}/status", json={"status": "PLANNED"}, headers=headers
    )
    assert same.status_code == 409

    invalid = api.patch(
        f"/api/v1/detections/{own['id']}/status", json={"status": "DONE"}, headers=headers
    )
    assert invalid.status_code == 422

    note = api.post(
        f"/api/v1/detections/{own['id']}/notes",
        json={"description": "Sahada doğrulandı"},
        headers=headers,
    )
    assert note.status_code == 201
    assert note.json()["entry_type"] == "REVIEW_NOTE"
    history = api.get(f"/api/v1/detections/{own['id']}/history").json()
    assert [h["entry_type"] for h in history] == ["STATUS_CHANGE", "REVIEW_NOTE"]

    api.post("/api/v1/auth/logout", headers=headers)
    headers2 = _login(api, "op2", "OpTwoPass123!")
    forbidden = api.patch(
        f"/api/v1/detections/{own['id']}/status", json={"status": "INVALID"}, headers=headers2
    )
    assert forbidden.status_code == 403
    assert api.get(f"/api/v1/detections/{own['id']}/history").status_code == 403
    assert api.get("/api/v1/detections/999999999").status_code == 404


def test_csv_export_is_scoped_and_injection_safe(api: TestClient, world: dict[str, int]) -> None:
    _login(api, "op1", "OpOnePass123!")
    resp = api.get("/api/v1/detections/export")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert "attachment" in resp.headers["content-disposition"]
    text_body = resp.content.decode("utf-8-sig")
    lines = text_body.strip().splitlines()
    assert lines[0].startswith("id;hasar_turu;hasar_sinifi")
    rows = list(csv.reader(lines[1:], delimiter=";"))
    assert all(len(r) == 14 for r in rows)
    assert {r[1] for r in rows} <= {"Çukur", "Çatlak"}
    assert all("," in r[3] and "." not in r[3] for r in rows)  # Turkish decimal mark
    assert all(re.fullmatch(r"\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d", r[7]) for r in rows)
    assert len(lines) == 4
    assert "'=HYPERLINK(evil)" in text_body
    assert "op2.mp4" not in text_body

    filtered = api.get("/api/v1/detections/export", params={"damage_type": "POTHOLE"})
    assert len(filtered.content.decode("utf-8-sig").strip().splitlines()) == 2


def test_dashboard_summary_trends_and_map(api: TestClient, world: dict[str, int]) -> None:
    _login(api, "op1", "OpOnePass123!")
    summary = api.get("/api/v1/dashboard/summary").json()
    assert summary["total"] == 3
    assert summary["critical_open"] == 1
    assert summary["by_damage_type"] == {"POTHOLE": 1, "CRACK": 2}
    assert summary["by_status"] == {"PENDING": 2, "COMPLETED": 1}
    assert summary["completion_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert (summary["with_gps"], summary["without_gps"]) == (1, 2)
    assert summary["critical"][0]["priority_level"] == "CRITICAL"
    assert len(summary["recent"]) == 3

    trends = api.get("/api/v1/dashboard/trends", params={"bucket": "day"}).json()
    assert trends["timezone"] == "Europe/Istanbul"
    assert sum(p["total"] for p in trends["points"]) == 3
    assert trends["points"][0]["bucket_start"] == "2026-11-20"

    incidents = api.get("/api/v1/map/incidents").json()
    assert incidents["total_with_gps"] == 1
    assert incidents["total_without_gps"] == 2
    assert incidents["items"][0]["latitude"] == pytest.approx(39.92)
    assert incidents["truncated"] is False


def test_system_model_reports_verified_weights_and_classes(
    pg_test_url: str, tmp_storage: Path, tmp_path: Path, world: dict[str, int]
) -> None:
    import hashlib

    weights = tmp_path / "candidate.pt"
    weights.write_bytes(b"fake-weights")
    digest = hashlib.sha256(b"fake-weights").hexdigest()
    classes_yaml = tmp_path / "classes.yaml"
    classes_yaml.write_text(
        "model_id: test/model\n"
        f"weights_sha256: {digest}\n"
        "expected_classes: [pothole, longitudinal_crack]\n"
        "mapping:\n"
        "  pothole: {damage_type: POTHOLE, rdd_code: D40}\n"
        "  longitudinal_crack: {damage_type: CRACK, rdd_code: D00}\n",
        encoding="utf-8",
    )
    settings = Settings(
        environment="test",
        database_url=pg_test_url,
        test_database_url=pg_test_url,
        storage_root=str(tmp_storage),
        model_weights_path=str(weights),
        model_classes_config_path=str(classes_yaml),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/system/model").status_code == 401
        _login(client, "op1", "OpOnePass123!")
        body = client.get("/api/v1/system/model").json()

    assert body["weights_file"] == "candidate.pt"
    assert body["weights_present"] is True
    assert body["sha256_verified"] is True
    assert [c["raw_class_name"] for c in body["classes"]] == ["pothole", "longitudinal_crack"]
    assert body["classes"][0]["damage_type"] == "POTHOLE"
    assert str(tmp_path) not in str(body)


def test_system_model_reports_surface_gate(
    pg_test_url: str, tmp_storage: Path, tmp_path: Path, world: dict[str, int]
) -> None:
    import hashlib

    gate_weights = tmp_path / "surface.pt"
    gate_weights.write_bytes(b"gate")
    fusion = tmp_path / "fusion.yaml"
    fusion.write_text(
        "members:\n"
        "  - name: cracks\n"
        f"    weights: {(tmp_path / 'c.pt').as_posix()}\n"
        f"    classes_config: {(tmp_path / 'c.yaml').as_posix()}\n"
        "    use_classes: [alligator_crack]\n"
        "surface_gate:\n"
        f"  weights: {gate_weights.as_posix()}\n"
        f"  weights_sha256: {hashlib.sha256(b'gate').hexdigest()}\n"
        "  suppress_classes: [alligator_crack]\n",
        encoding="utf-8",
    )
    settings = Settings(
        environment="test",
        database_url=pg_test_url,
        test_database_url=pg_test_url,
        storage_root=str(tmp_storage),
        vision_fusion_config_path=str(fusion),
    )
    with TestClient(create_app(settings)) as client:
        _login(client, "op1", "OpOnePass123!")
        body = client.get("/api/v1/system/model").json()

    gate = body["surface_gate"]
    assert gate["weights_file"] == "surface.pt"
    assert gate["weights_present"] is True and gate["sha256_verified"] is True
    assert gate["gated_surfaces"] == ["paving"]
    assert gate["suppress_classes"] == ["alligator_crack"]
    assert gate["every_n_frames"] == 5 and gate["window"] == 3
    assert gate["min_probability"] == pytest.approx(0.6)
    assert str(tmp_path) not in str(body)


def test_nearby_lists_same_damage_point_scoped_and_within_radius(
    api: TestClient, world: dict[str, int], pg_engine: Engine
) -> None:
    factory = create_session_factory(pg_engine)
    with factory() as db:
        base = db.execute(
            text("SELECT id FROM detections WHERE event_key = :k"), {"k": f"a7-{world['s1']}-0"}
        ).scalar_one()
        no_gps = db.execute(
            text("SELECT id FROM detections WHERE event_key = :k"), {"k": f"a7-{world['s1']}-1"}
        ).scalar_one()
        db.add_all(
            [
                # ~8 m north, same owner -> visible to op1
                _detection(world["s1"], 10, latitude=39.920072, longitude=32.85),
                # ~8 m east, other operator's session -> only admin sees it
                _detection(world["s2"], 11, latitude=39.92, longitude=32.850094),
                # ~40 m away -> outside the 15 m recurrence radius
                _detection(world["s1"], 12, latitude=39.92036, longitude=32.85),
            ]
        )
        db.commit()

    _login(api, "op1", "OpOnePass123!")
    body = api.get(f"/api/v1/detections/{base}/nearby").json()
    assert body["radius_m"] == 15
    assert [i["event_key"] for i in body["items"]] == [f"a7-{world['s1']}-10"]
    assert 7 < body["items"][0]["distance_m"] < 9
    assert api.get(f"/api/v1/detections/{no_gps}/nearby").json()["items"] == []

    _login(api, "admin", "AdminPass123!")
    keys = {i["event_key"] for i in api.get(f"/api/v1/detections/{base}/nearby").json()["items"]}
    assert keys == {f"a7-{world['s1']}-10", f"a7-{world['s2']}-11"}


def test_work_order_lifecycle_plan_list_and_scope(
    api: TestClient, world: dict[str, int], pg_engine: Engine
) -> None:
    factory = create_session_factory(pg_engine)
    with factory() as db:
        ids = dict(
            db.execute(
                text("SELECT event_key, id FROM detections WHERE event_key LIKE 'a7-%'")
            ).all()
        )
    det0, det2 = ids[f"a7-{world['s1']}-0"], ids[f"a7-{world['s1']}-2"]
    other = ids[f"a7-{world['s2']}-3"]

    h = _login(api, "op1", "OpOnePass123!")
    assert api.get(f"/api/v1/detections/{det0}/work-order").json() is None

    created = api.put(
        f"/api/v1/detections/{det0}/work-order",
        json={"team": "Asfalt Ekibi 2", "planned_date": "2020-01-15", "estimated_cost": "12500.50"},
        headers=h,
    )
    assert created.status_code == 200, created.text
    wo = created.json()
    assert wo["status"] == "PLANNED" and wo["overdue"] is True
    assert wo["estimated_cost"] == 12500.5 and wo["created_by_name"] == "A7 Op1"

    detail = api.get(f"/api/v1/detections/{det0}").json()
    assert detail["status"] == "PLANNED"
    assert detail["status_history"][-1]["description"] == (
        "İş emri oluşturuldu: Asfalt Ekibi 2, 15.01.2020"
    )

    assert (
        api.put(
            f"/api/v1/detections/{det2}/work-order", json={"estimated_cost": "-1"}, headers=h
        ).status_code
        == 422
    )
    api.put(f"/api/v1/detections/{det2}/work-order", json={"planned_date": "2999-01-01"}, headers=h)

    plan = api.get("/api/v1/maintenance/work-orders").json()
    assert [i["detection_id"] for i in plan["items"]] == [det0, det2]  # soonest first
    assert plan["summary"] == {
        "total": 2,
        "open": 2,
        "overdue": 1,
        "completed": 0,
        "estimated_cost_open": 12500.5,
        "actual_cost_completed": 0.0,
    }
    overdue = api.get("/api/v1/maintenance/work-orders", params={"status": "overdue"}).json()
    assert [i["detection_id"] for i in overdue["items"]] == [det0]

    # Completing the detection completes its work order
    api.put(
        f"/api/v1/detections/{det0}/work-order",
        json={"team": "Asfalt Ekibi 2", "planned_date": "2020-01-15", "actual_cost": "11000"},
        headers=h,
    )
    assert (
        api.patch(
            f"/api/v1/detections/{det0}/status", json={"status": "COMPLETED"}, headers=h
        ).status_code
        == 200
    )
    done = api.get("/api/v1/maintenance/work-orders", params={"status": "completed"}).json()
    assert done["items"][0]["completed_at"] is not None
    assert done["summary"]["actual_cost_completed"] == 11000.0
    assert done["summary"]["overdue"] == 0

    # Another operator's detection: no access, and not in op1's plan
    assert api.put(f"/api/v1/detections/{other}/work-order", json={}, headers=h).status_code == 403
    h = _login(api, "op2", "OpTwoPass123!")
    assert (
        api.get("/api/v1/maintenance/work-orders", params={"status": "all"}).json()["summary"][
            "total"
        ]
        == 0
    )


def test_pdf_report_is_turkish_scoped_and_embeds_evidence(
    api: TestClient, world: dict[str, int], pg_engine: Engine, tmp_storage: Path
) -> None:
    import io

    import cv2
    import numpy as np
    from pypdf import PdfReader

    from app.models import Evidence

    factory = create_session_factory(pg_engine)
    with factory() as db:
        det0 = db.execute(
            text("SELECT id FROM detections WHERE event_key = :k"), {"k": f"a7-{world['s1']}-0"}
        ).scalar_one()
        rel = f"evidence/s{world['s1']}/ev0.jpg"
        (tmp_storage / rel).parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", np.full((120, 160, 3), 90, dtype=np.uint8))
        assert ok
        (tmp_storage / rel).write_bytes(buf.tobytes())
        db.add(
            Evidence(
                detection_id=det0,
                original_image_path=rel,
                annotated_image_path=rel,
                thumbnail_path=rel,
            )
        )
        db.commit()

    h = _login(api, "op1", "OpOnePass123!")
    api.put(
        f"/api/v1/detections/{det0}/work-order",
        json={"team": "Asfalt Ekibi 2", "planned_date": "2020-01-15", "estimated_cost": "1500"},
        headers=h,
    )
    resp = api.get("/api/v1/reports/detections.pdf")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "application/pdf"
    assert "roadguard_hasar_raporu_" in resp.headers["content-disposition"]
    reader = PdfReader(io.BytesIO(resp.content))
    # normalize whitespace: table cells wrap text across lines
    body = " ".join(" ".join(page.extract_text() for page in reader.pages).split())
    for expected in (
        "Yol Hasarı Raporu",
        "Hazırlayan: A7 Op1",
        "Çukur",
        "Kritik",
        "İncelenecek",
        "Asfalt Ekibi 2 · 15.01.2020",
        "1.500,00 ₺",
        "Kanıt Görselleri",
    ):
        assert expected in body, expected
    assert sum(len(p.images) for p in reader.pages) == 1
    assert "op2.mp4" not in body  # other operator's detection is out of scope

    filtered = api.get("/api/v1/reports/detections.pdf", params={"damage_type": "POTHOLE"})
    text_f = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(filtered.content)).pages)
    assert "Tür: Çukur" in text_f and "Boyuna çatlak" not in text_f
