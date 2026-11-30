"""Unit tests for test-database isolation guards."""

import pytest

from tests.conftest import InvalidTestDatabaseConfigError, validate_test_database_url

DEV_URL = "postgresql+psycopg://roadguard:secret@localhost:5432/roadguard"


def test_accepts_valid_test_database_url() -> None:
    test_url = "postgresql+psycopg://roadguard_test:roadguard_test@localhost:5433/roadguard_test"
    assert validate_test_database_url(test_url, DEV_URL) == test_url


@pytest.mark.parametrize("bad_url", [None, "", "   "])
def test_rejects_missing_test_database_url(bad_url: str | None) -> None:
    with pytest.raises(InvalidTestDatabaseConfigError, match="not configured"):
        validate_test_database_url(bad_url, DEV_URL)


def test_rejects_sqlite_fallback() -> None:
    with pytest.raises(InvalidTestDatabaseConfigError, match="PostgreSQL"):
        validate_test_database_url("sqlite:///./roadguard_test.db", DEV_URL)


def test_rejects_database_name_without_test_suffix() -> None:
    url = "postgresql+psycopg://roadguard:secret@localhost:5433/roadguard"
    with pytest.raises(InvalidTestDatabaseConfigError, match="_test"):
        validate_test_database_url(url, DEV_URL)


def test_rejects_same_target_as_dev_database() -> None:
    dev_with_test_name = "postgresql+psycopg://roadguard:secret@localhost:5432/roadguard_test"
    with pytest.raises(InvalidTestDatabaseConfigError, match="must not point to the same"):
        validate_test_database_url(dev_with_test_name, dev_with_test_name)
