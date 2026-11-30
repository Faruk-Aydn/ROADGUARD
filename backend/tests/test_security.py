"""Unit tests for Argon2 password hashing, JWT tokens, and production secret rules."""

from datetime import timedelta
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def _dev_settings(tmp_path: Path) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    return Settings(
        _env_file=env_file,
        environment="development",
        jwt_secret_key="test-secret-key-at-least-32-characters-long",
    )


def test_argon2_hash_and_verify_roundtrip() -> None:
    hashed = hash_password("RoadGuard!2026")
    assert hashed.startswith("$argon2")
    assert verify_password("RoadGuard!2026", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_jwt_create_and_decode(tmp_path: Path) -> None:
    settings = _dev_settings(tmp_path)
    token = create_access_token(user_id=7, role="ADMIN", settings=settings)
    payload = decode_access_token(token, settings)

    assert payload["sub"] == "7"
    assert payload["role"] == "ADMIN"


def test_tampered_or_expired_jwt_rejected(tmp_path: Path) -> None:
    settings = _dev_settings(tmp_path)
    token = create_access_token(user_id=7, role="ADMIN", settings=settings)

    with pytest.raises(AppError) as exc_tampered:
        decode_access_token(f"{token}x", settings)
    assert exc_tampered.value.status_code == 401
    assert exc_tampered.value.code == "INVALID_TOKEN"

    expired = create_access_token(
        user_id=7,
        role="ADMIN",
        settings=settings,
        expires_delta=timedelta(seconds=-5),
    )
    with pytest.raises(AppError) as exc_expired:
        decode_access_token(expired, settings)
    assert exc_expired.value.status_code == 401


def test_production_rejects_default_or_short_jwt_secret(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        Settings(_env_file=env_file, environment="production")

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        Settings(_env_file=env_file, environment="production", jwt_secret_key="too-short")
