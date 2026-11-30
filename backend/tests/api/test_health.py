"""Tests for /api/v1/system/health and global error envelope."""

from fastapi.testclient import TestClient

from app.api.v1.system import get_db_health_checker
from app.core.config import Settings
from app.core.logging import redact_sensitive_text
from app.main import create_app


def test_health_returns_ok_when_database_connected(test_settings: Settings) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_db_health_checker] = lambda: (lambda: (True, None))

    with TestClient(app) as client:
        response = client.get("/api/v1/system/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "roadguard-backend"
    assert payload["database"] == {"status": "connected", "detail": None}
    assert "timestamp_utc" in payload


def test_health_returns_degraded_when_database_unreachable(test_settings: Settings) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_db_health_checker] = lambda: (
        lambda: (False, "OperationalError")
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/system/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == {"status": "unreachable", "detail": "OperationalError"}


def test_unknown_route_returns_consistent_error_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/nonexistent")

    assert response.status_code == 404
    payload = response.json()
    assert payload["error"]["code"] == "NOT_FOUND"
    assert "message" in payload["error"]


def test_log_redaction_masks_db_passwords_and_tokens() -> None:
    raw = (
        "Connecting to postgresql+psycopg://roadguard:s3cr3t@localhost:5432/roadguard "
        "token=abc123"
    )
    redacted = redact_sensitive_text(raw)
    assert "s3cr3t" not in redacted
    assert "abc123" not in redacted
    assert "***" in redacted
