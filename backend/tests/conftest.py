"""Pytest configuration, temporary storage fixture, and test-database guards."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

from app.core.config import Settings
from app.main import create_app


class InvalidTestDatabaseConfigError(ValueError):
    """Raised when TEST_DATABASE_URL violates safety rules."""


def validate_test_database_url(test_url: str | None, dev_url: str | None) -> str:
    """Validate that the test database is PostgreSQL, ends with `_test`, and differs from dev.

    Never falls back to SQLite or the development database.
    """
    if not test_url or not test_url.strip():
        raise InvalidTestDatabaseConfigError(
            "TEST_DATABASE_URL is not configured; PostgreSQL test database is required."
        )

    parsed_test = make_url(test_url.strip())
    if not parsed_test.drivername.startswith("postgresql"):
        raise InvalidTestDatabaseConfigError(
            f"Test database must use PostgreSQL, got driver '{parsed_test.drivername}'."
        )

    if not parsed_test.database or not parsed_test.database.endswith("_test"):
        raise InvalidTestDatabaseConfigError(
            f"Test database name must end with '_test', got '{parsed_test.database}'."
        )

    if dev_url and dev_url.strip():
        parsed_dev = make_url(dev_url.strip())
        same_target = (
            parsed_test.host == parsed_dev.host
            and (parsed_test.port or 5432) == (parsed_dev.port or 5432)
            and parsed_test.database == parsed_dev.database
        )
        if same_target or test_url.strip() == dev_url.strip():
            raise InvalidTestDatabaseConfigError(
                "TEST_DATABASE_URL must not point to the same database as DATABASE_URL."
            )

    return test_url.strip()


@pytest.fixture()
def tmp_storage(tmp_path: Path) -> Path:
    """Provide an isolated temporary storage directory so tests never touch ./storage."""
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir


@pytest.fixture()
def test_settings(tmp_storage: Path) -> Settings:
    """Create isolated application settings for API unit tests."""
    return Settings(
        environment="test",
        database_url="postgresql+psycopg://roadguard_test:roadguard_test@localhost:5433/roadguard_test",
        test_database_url="postgresql+psycopg://roadguard_test:roadguard_test@localhost:5433/roadguard_test",
        storage_root=str(tmp_storage),
    )


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    """Return a FastAPI TestClient wired to isolated test settings."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client
