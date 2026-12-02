"""Argon2 password hashing and JWT token creation/verification helpers."""

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from pwdlib import PasswordHash

from app.core.config import Settings
from app.core.errors import AppError

_password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2."""
    return _password_hasher.hash(password)


_DUMMY_HASH: str | None = None


def verify_password_or_dummy(password: str, password_hash: str | None) -> bool:
    """Verify a password; when the user is unknown, burn equivalent time and return False.

    Keeps login response time independent of whether the e-mail exists.
    """
    global _DUMMY_HASH
    if password_hash is None:
        if _DUMMY_HASH is None:
            _DUMMY_HASH = hash_password("roadguard-dummy-password")
        verify_password(password, _DUMMY_HASH)
        return False
    return verify_password(password, password_hash)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    return _password_hasher.verify(password, password_hash)


def create_access_token(
    user_id: int,
    role: str,
    settings: Settings,
    *,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT carrying subject user ID, role, and UTC expiry."""
    now = datetime.now(UTC)
    expire = now + (expires_delta or timedelta(minutes=settings.jwt_expire_minutes))
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and validate a JWT access token, raising AppError(401) on failure."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp"]},
        )
    except jwt.PyJWTError as exc:
        raise AppError(
            status_code=401,
            code="INVALID_TOKEN",
            message="Oturum geçersiz veya süresi dolmuş.",
        ) from exc

    if not isinstance(payload, dict) or not payload.get("sub"):
        raise AppError(
            status_code=401,
            code="INVALID_TOKEN",
            message="Oturum bilgisi doğrulanamadı.",
        )
    return payload
