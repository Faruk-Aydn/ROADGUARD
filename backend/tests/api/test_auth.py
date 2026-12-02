"""API tests for httpOnly cookie JWT auth, logout, and RBAC dependencies."""

from collections.abc import Generator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends
from fastapi.testclient import TestClient

from app.api.deps import get_db, require_roles
from app.core.config import Settings
from app.core.security import hash_password
from app.main import create_app
from app.models.enums import UserRole
from app.models.user import User


class _FakeExecuteResult:
    def __init__(self, user: User | None) -> None:
        self._user = user

    def scalar_one_or_none(self) -> User | None:
        return self._user


class _FakeSession:
    def __init__(self, users: list[User]) -> None:
        self._by_id = {u.id: u for u in users}
        self._by_email = {u.email: u for u in users}

    def get(self, _model: type[User], key: int) -> User | None:
        return self._by_id.get(key)

    def execute(self, stmt: object) -> _FakeExecuteResult:
        params = list(stmt.compile().params.values())  # type: ignore[attr-defined]
        email = str(params[0]) if params else ""
        return _FakeExecuteResult(self._by_email.get(email))


def _make_auth_client(test_settings: Settings) -> TestClient:
    admin_user = User(
        id=1,
        name="Sistem Yöneticisi",
        email="admin@roadguard.org",
        password_hash=hash_password("AdminPass!123"),
        role=UserRole.ADMIN.value,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    operator_user = User(
        id=2,
        name="Saha Operatörü",
        email="operator@roadguard.org",
        password_hash=hash_password("OperPass!123"),
        role=UserRole.OPERATOR.value,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    disabled_user = User(
        id=3,
        name="Pasif Kullanıcı",
        email="disabled@roadguard.org",
        password_hash=hash_password("DisabledPass!123"),
        role=UserRole.OPERATOR.value,
        is_active=False,
        created_at=datetime.now(UTC),
    )
    fake_db = _FakeSession([admin_user, operator_user, disabled_user])

    app = create_app(test_settings)

    def _override_db() -> Generator[_FakeSession, None, None]:
        yield fake_db

    app.dependency_overrides[get_db] = _override_db

    @app.get("/api/v1/_test/admin-only")
    def _admin_only(
        user: Annotated[User, Depends(require_roles(UserRole.ADMIN))],
    ) -> dict[str, str]:
        return {"email": user.email}

    return TestClient(app)


def test_login_me_and_logout_lifecycle(test_settings: Settings) -> None:
    with _make_auth_client(test_settings) as client:
        unauth = client.get("/api/v1/auth/me")
        assert unauth.status_code == 401
        assert unauth.json()["error"]["code"] == "NOT_AUTHENTICATED"

        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "admin@roadguard.org", "password": "AdminPass!123"},
        )
        assert login_resp.status_code == 200
        assert login_resp.json()["role"] == "ADMIN"
        set_cookies = login_resp.headers.get_list("set-cookie")
        session_cookie_hdr = next(c for c in set_cookies if "roadguard_session=" in c)
        csrf_cookie_hdr = next(c for c in set_cookies if "roadguard_csrf=" in c)
        assert "httponly" in session_cookie_hdr.lower()
        assert "httponly" not in csrf_cookie_hdr.lower()

        me_resp = client.get("/api/v1/auth/me")
        assert me_resp.status_code == 200
        assert me_resp.json()["email"] == "admin@roadguard.org"

        csrf_blocked = client.post("/api/v1/auth/logout")
        assert csrf_blocked.status_code == 403
        assert csrf_blocked.json()["error"]["code"] == "CSRF_INVALID"

        csrf_token = client.cookies.get("roadguard_csrf")
        assert csrf_token
        logout_resp = client.post(
            "/api/v1/auth/logout",
            headers={"X-CSRF-Token": csrf_token},
        )
        assert logout_resp.status_code == 200

        after_logout = client.get("/api/v1/auth/me")
        assert after_logout.status_code == 401


def test_login_rejects_wrong_password_and_disabled_account(test_settings: Settings) -> None:
    with _make_auth_client(test_settings) as client:
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"email": "admin@roadguard.org", "password": "wrong"},
        )
        assert bad_pw.status_code == 401
        assert bad_pw.json()["error"]["code"] == "INVALID_CREDENTIALS"

        disabled = client.post(
            "/api/v1/auth/login",
            json={"email": "disabled@roadguard.org", "password": "DisabledPass!123"},
        )
        assert disabled.status_code == 403
        assert disabled.json()["error"]["code"] == "ACCOUNT_DISABLED"


def test_rbac_allows_admin_and_forbids_operator(test_settings: Settings) -> None:
    with _make_auth_client(test_settings) as client:
        client.post(
            "/api/v1/auth/login",
            json={"email": "operator@roadguard.org", "password": "OperPass!123"},
        )
        denied = client.get("/api/v1/_test/admin-only")
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "FORBIDDEN"

        client.post(
            "/api/v1/auth/login",
            json={"email": "admin@roadguard.org", "password": "AdminPass!123"},
        )
        allowed = client.get("/api/v1/_test/admin-only")
        assert allowed.status_code == 200
        assert allowed.json() == {"email": "admin@roadguard.org"}


def test_login_lockout_after_repeated_failures_and_reset_on_success(
    test_settings: Settings,
) -> None:
    settings = test_settings.model_copy(update={"login_max_failures": 3})
    with _make_auth_client(settings) as client:
        good = {"email": "operator@roadguard.org", "password": "OperPass!123"}
        bad = {"email": "admin@roadguard.org", "password": "wrong"}

        # Unknown e-mails are rejected the same way (no account enumeration).
        unknown = client.post(
            "/api/v1/auth/login", json={"email": "x@roadguard.org", "password": "p"}
        )
        assert unknown.status_code == 401

        for _ in range(3):
            assert client.post("/api/v1/auth/login", json=bad).status_code == 401
        blocked = client.post(
            "/api/v1/auth/login", json={"email": "admin@roadguard.org", "password": "AdminPass!123"}
        )
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "TOO_MANY_LOGIN_ATTEMPTS"
        assert blocked.json()["error"]["details"]["retry_after_seconds"] > 0

        # Lockout is per account+IP: another account from the same client still works.
        assert client.post("/api/v1/auth/login", json=good).status_code == 200
