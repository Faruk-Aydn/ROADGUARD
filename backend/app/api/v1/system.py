"""System health and status endpoints."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.db.session import check_database_health

router = APIRouter()

DbHealthChecker = Callable[[], tuple[bool, str | None]]


class DatabaseHealthResponse(BaseModel):
    status: Literal["connected", "unreachable"]
    detail: str | None = None


class SystemHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    database: DatabaseHealthResponse
    timestamp_utc: str


def _resolve_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def get_db_health_checker(request: Request) -> DbHealthChecker:
    """Return callable performing a real DB connectivity check."""
    settings = _resolve_settings(request)
    return lambda: check_database_health(settings.database_url)


@router.get("/health", response_model=SystemHealthResponse)
def get_system_health(
    request: Request,
    db_checker: Annotated[DbHealthChecker, Depends(get_db_health_checker)],
) -> SystemHealthResponse:
    """Report backend and real PostgreSQL connectivity status."""
    settings = _resolve_settings(request)
    db_ok, db_error = db_checker()
    return SystemHealthResponse(
        status="ok" if db_ok else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        database=DatabaseHealthResponse(
            status="connected" if db_ok else "unreachable",
            detail=None if db_ok else db_error,
        ),
        timestamp_utc=datetime.now(UTC).isoformat(),
    )
