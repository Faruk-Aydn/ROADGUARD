"""PostgreSQL integration tests for ADMIN user management."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import Settings
from app.core.security import hash_password
from app.db.session import create_session_factory
from app.main import create_app
from app.models import User
from app.models.enums import UserRole
from tests.api.test_detection_management_api import pg_engine, pg_test_url  # noqa: F401

DOMAIN = "@a10users.org"


@pytest.fixture
def api(pg_test_url: str, pg_engine, tmp_storage: Path) -> Generator[TestClient, None, None]:  # noqa: ANN001, F811
    factory = create_session_factory(pg_engine)

    def _wipe() -> None:
        with factory() as db:
            db.execute(text(f"DELETE FROM users WHERE email LIKE '%{DOMAIN}'"))
            db.commit()

    _wipe()
    with factory() as db:
        db.add_all(
            [
                User(
                    name="Admin",
                    email=f"admin{DOMAIN}",
                    password_hash=hash_password("AdminPass123!"),
                    role=UserRole.ADMIN.value,
                    is_active=True,
                ),
                User(
                    name="Op",
                    email=f"op{DOMAIN}",
                    password_hash=hash_password("OpPass12345!"),
                    role=UserRole.OPERATOR.value,
                    is_active=True,
                ),
            ]
        )
        db.commit()
    settings = Settings(
        environment="test",
        database_url=pg_test_url,
        test_database_url=pg_test_url,
        storage_root=str(tmp_storage),
    )
    with TestClient(create_app(settings)) as client:
        yield client
    _wipe()


def _login(client: TestClient, who: str, password: str) -> dict[str, str]:
    r = client.post("/api/v1/auth/login", json={"email": f"{who}{DOMAIN}", "password": password})
    assert r.status_code == 200, r.text
    return {"X-CSRF-Token": r.cookies.get("roadguard_csrf") or ""}


def test_operator_cannot_manage_users(api: TestClient) -> None:
    h = _login(api, "op", "OpPass12345!")
    assert api.get("/api/v1/users").status_code == 403
    r = api.post(
        "/api/v1/users",
        json={"name": "X Y", "email": f"x{DOMAIN}", "password": "LongEnough123"},
        headers=h,
    )
    assert r.status_code == 403


def test_admin_creates_updates_resets_and_is_protected(api: TestClient) -> None:
    h = _login(api, "admin", "AdminPass123!")
    created = api.post(
        "/api/v1/users",
        json={"name": "Yeni Operatör", "email": f"New{DOMAIN}", "password": "Strong-Pass-1"},
        headers=h,
    )
    assert created.status_code == 201
    new_user = created.json()
    assert new_user["email"] == f"new{DOMAIN}" and new_user["role"] == "OPERATOR"
    assert "password" not in str(new_user).lower()

    dup = api.post(
        "/api/v1/users",
        json={"name": "Dup", "email": f"new{DOMAIN}", "password": "Strong-Pass-1"},
        headers=h,
    )
    assert dup.status_code == 409
    weak = api.post(
        "/api/v1/users",
        json={"name": "Weak", "email": f"weak{DOMAIN}", "password": "short"},
        headers=h,
    )
    assert weak.status_code == 422

    users = api.get("/api/v1/users").json()
    me = next(u for u in users if u["email"] == f"admin{DOMAIN}")
    assert (
        api.patch(f"/api/v1/users/{me['id']}", json={"is_active": False}, headers=h).status_code
        == 409
    )
    assert (
        api.patch(f"/api/v1/users/{me['id']}", json={"role": "OPERATOR"}, headers=h).status_code
        == 409
    )

    off = api.patch(f"/api/v1/users/{new_user['id']}", json={"is_active": False}, headers=h)
    assert off.status_code == 200 and off.json()["is_active"] is False

    reset = api.post(
        f"/api/v1/users/{new_user['id']}/password", json={"password": "Another-Pass-2"}, headers=h
    )
    assert reset.status_code == 200
    # Disabled account cannot log in even with the new password.
    blocked = api.post(
        "/api/v1/auth/login", json={"email": f"new{DOMAIN}", "password": "Another-Pass-2"}
    )
    assert blocked.status_code == 403

    api.patch(f"/api/v1/users/{new_user['id']}", json={"is_active": True}, headers=h)
    _login(api, "new", "Another-Pass-2")
    assert api.get("/api/v1/auth/me").json()["email"] == f"new{DOMAIN}"
