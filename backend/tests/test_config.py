"""Unit tests for Settings database URL derivation and UTF-8 BOM handling."""

from pathlib import Path

import pytest
from sqlalchemy.engine import make_url

from app.core.config import Settings

_ENV_KEYS = (
    "DATABASE_URL",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
)


@pytest.fixture(autouse=True)
def _clear_db_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_derives_database_url_from_postgres_fields(tmp_path: Path) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    special_password = "a@b:c/d?e#f%g+h!i=j"
    settings = Settings(
        _env_file=empty_env,
        postgres_host="127.0.0.1",
        postgres_port=5432,
        postgres_db="roadguard",
        postgres_user="roadguard",
        postgres_password=special_password,
    )

    parsed = make_url(settings.database_url)
    assert parsed.drivername == "postgresql+psycopg"
    assert parsed.host == "127.0.0.1"
    assert parsed.port == 5432
    assert parsed.database == "roadguard"
    assert parsed.username == "roadguard"
    assert parsed.password == special_password


def test_explicit_database_url_overrides_postgres_fields(tmp_path: Path) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    explicit = "postgresql+psycopg://custom:pw@127.0.0.1:5439/customdb"
    settings = Settings(
        _env_file=empty_env,
        database_url=explicit,
        postgres_db="ignored_db",
        postgres_password="ignored_password",
    )

    assert settings.database_url == explicit


def test_loads_utf8_bom_env_file_cleanly(tmp_path: Path) -> None:
    bom_env = tmp_path / ".env"
    bom_env.write_text(
        "POSTGRES_DB=roadguard_bom\nPOSTGRES_USER=rg_user\nPOSTGRES_PASSWORD=bom_secret\n",
        encoding="utf-8-sig",
    )

    settings = Settings(_env_file=bom_env)
    parsed = make_url(settings.database_url)
    assert settings.postgres_db == "roadguard_bom"
    assert parsed.database == "roadguard_bom"
    assert parsed.username == "rg_user"
    assert parsed.password == "bom_secret"
