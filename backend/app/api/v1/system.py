"""System health and status endpoints including real PostgreSQL and VisionWorker probes."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.models.analysis_session import AnalysisSession
from app.models.app_setting import AppSetting
from app.models.enums import SessionStatus

router = APIRouter()

DbHealthChecker = Callable[[], tuple[bool, str | None]]


class DatabaseHealthResponse(BaseModel):
    status: Literal["connected", "unreachable"]
    detail: str | None = None


class WorkerHealthResponse(BaseModel):
    status: Literal["online", "stale", "offline"]
    active: bool
    last_heartbeat_utc: str | None = None
    last_completed_at_utc: str | None = None
    queued_jobs: int = 0
    processing_jobs: int = 0


class SystemHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    database: DatabaseHealthResponse
    worker: WorkerHealthResponse | None = None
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


def _probe_worker_health(request: Request, settings: Settings) -> WorkerHealthResponse:
    session_factory = getattr(request.app.state, "session_factory", None)
    temp_engine = None
    try:
        if session_factory is None:
            temp_engine = create_db_engine(settings.database_url, connect_timeout=2)
            session_factory = create_session_factory(temp_engine)

        db: Session
        with session_factory() as db:
            queued_jobs = int(
                db.execute(
                    select(func.count(AnalysisSession.id)).where(
                        AnalysisSession.status == SessionStatus.QUEUED.value
                    )
                ).scalar_one()
            )
            processing_jobs = int(
                db.execute(
                    select(func.count(AnalysisSession.id)).where(
                        AnalysisSession.status == SessionStatus.PROCESSING.value
                    )
                ).scalar_one()
            )
            last_completed = db.execute(
                select(func.max(AnalysisSession.ended_at)).where(
                    AnalysisSession.status == SessionStatus.COMPLETED.value
                )
            ).scalar_one_or_none()
            hb_setting = db.get(AppSetting, "vision_worker_heartbeat")

        last_heartbeat_utc: str | None = None
        worker_status: Literal["online", "stale", "offline"] = "offline"
        active = False

        if hb_setting is not None and isinstance(hb_setting.value, dict):
            raw_hb = hb_setting.value.get("last_heartbeat_utc")
            if isinstance(raw_hb, str) and raw_hb.strip():
                last_heartbeat_utc = raw_hb
                try:
                    parsed_hb = datetime.fromisoformat(raw_hb)
                    if parsed_hb.tzinfo is None:
                        parsed_hb = parsed_hb.replace(tzinfo=UTC)
                    age_seconds = (datetime.now(UTC) - parsed_hb).total_seconds()
                    if age_seconds <= settings.worker_stale_lock_seconds:
                        worker_status = "online"
                        active = True
                    else:
                        worker_status = "stale"
                except ValueError:
                    worker_status = "offline"

        return WorkerHealthResponse(
            status=worker_status,
            active=active,
            last_heartbeat_utc=last_heartbeat_utc,
            last_completed_at_utc=last_completed.isoformat() if last_completed else None,
            queued_jobs=queued_jobs,
            processing_jobs=processing_jobs,
        )
    except SQLAlchemyError:
        return WorkerHealthResponse(status="offline", active=False)
    finally:
        if temp_engine is not None:
            temp_engine.dispose()


@router.get("/health", response_model=SystemHealthResponse)
def get_system_health(
    request: Request,
    db_checker: Annotated[DbHealthChecker, Depends(get_db_health_checker)],
) -> SystemHealthResponse:
    """Report backend, real PostgreSQL connectivity, and live VisionWorker status."""
    settings = _resolve_settings(request)
    db_ok, db_error = db_checker()
    worker_health = (
        _probe_worker_health(request, settings)
        if db_ok
        else WorkerHealthResponse(status="offline", active=False)
    )
    return SystemHealthResponse(
        status="ok" if db_ok else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        database=DatabaseHealthResponse(
            status="connected" if db_ok else "unreachable",
            detail=None if db_ok else db_error,
        ),
        worker=worker_health,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )
