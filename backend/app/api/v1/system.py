"""System health and status endpoints including real PostgreSQL and VisionWorker probes."""

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.api.v1.analyses import sanitize_error_message
from app.core.config import Settings, get_settings
from app.db.session import check_database_health, create_db_engine, create_session_factory
from app.models.analysis_session import AnalysisSession
from app.models.app_setting import AppSetting
from app.models.enums import SessionStatus
from app.models.system_error import SystemErrorLog
from app.models.user import User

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


# ---------------------------------------------------------------------------
# Model and runtime information (A8 Model ve Sistem)
# ---------------------------------------------------------------------------


class ModelClassInfo(BaseModel):
    raw_class_name: str
    damage_type: str
    rdd_code: str | None = None


class RecentErrorInfo(BaseModel):
    id: int
    component: str
    level: str
    message: str
    created_at: datetime


class FusionMemberInfo(BaseModel):
    name: str
    weights_file: str
    weights_present: bool
    sha256_verified: bool
    use_classes: list[str]
    min_confidence: float | None
    tta: bool = False  # test-time augmentation on uploaded images only
    single_frame_only: bool = False  # uploads only, never live camera / video


class SurfaceGateInfo(BaseModel):
    """Road-surface gate of the fusion config: crack classes muted on paving (tracking only)."""

    weights_file: str
    weights_present: bool
    sha256_verified: bool
    gated_surfaces: list[str]
    suppress_classes: list[str]
    every_n_frames: int
    window: int
    min_probability: float


class ModelInfoResponse(BaseModel):
    model_id: str | None
    weights_file: str
    weights_present: bool
    weights_sha256: str | None
    expected_sha256: str | None
    sha256_verified: bool
    weights_size_bytes: int | None
    classes: list[ModelClassInfo]
    default_confidence_threshold: float
    device_preference: str
    worker_device: str | None
    worker_state: str | None
    measured_sessions: int
    avg_fps: float | None
    avg_latency_ms: float | None
    recent_errors: list[RecentErrorInfo]
    fusion_members: list[FusionMemberInfo] = []
    surface_gate: SurfaceGateInfo | None = None


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _SHA_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


def _load_class_config(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _surface_gate_info(settings: Settings, raw: Any) -> SurfaceGateInfo | None:
    if not isinstance(raw, dict):
        return None
    from pydantic import ValidationError
    from roadguard_vision.surface import SurfaceGateConfig

    try:
        cfg = SurfaceGateConfig.model_validate(raw)
    except ValidationError:
        return None
    weights = settings._resolve_repo_path(cfg.weights)
    present = weights.is_file()
    sha = _file_sha256(weights) if present else None
    return SurfaceGateInfo(
        weights_file=weights.name,
        weights_present=present,
        sha256_verified=bool(
            sha and cfg.weights_sha256 and sha.lower() == cfg.weights_sha256.lower()
        ),
        gated_surfaces=list(cfg.gated_surfaces),
        suppress_classes=list(cfg.suppress_classes),
        every_n_frames=cfg.every_n_frames,
        window=cfg.window,
        min_probability=cfg.min_probability,
    )


@router.get("/model", response_model=ModelInfoResponse)
def get_model_info(
    request: Request,
    _user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ModelInfoResponse:
    """Report the configured model, verified checkpoint hash, class mapping, and measured perf."""
    settings = _resolve_settings(request)
    weights_path = settings.resolved_model_weights_path
    class_cfg = _load_class_config(settings.resolved_model_classes_config_path)
    mapping = class_cfg.get("mapping") or {}
    classes = [
        ModelClassInfo(
            raw_class_name=str(name),
            damage_type=str((mapping.get(name) or {}).get("damage_type", "")),
            rdd_code=(mapping.get(name) or {}).get("rdd_code"),
        )
        for name in class_cfg.get("expected_classes") or []
    ]

    present = weights_path.is_file()
    sha = _file_sha256(weights_path) if present else None
    expected = class_cfg.get("weights_sha256")

    perf = db.execute(
        select(
            func.count(AnalysisSession.id),
            func.avg(AnalysisSession.avg_fps),
            func.avg(AnalysisSession.avg_latency_ms),
        ).where(
            AnalysisSession.status == SessionStatus.COMPLETED.value,
            AnalysisSession.source_type == "VIDEO",
            AnalysisSession.avg_fps.is_not(None),
        )
    ).one()

    heartbeat = db.get(AppSetting, "vision_worker_heartbeat")
    hb_value: dict[str, Any] = {}
    if heartbeat is not None and isinstance(heartbeat.value, dict):
        hb_value = heartbeat.value

    errors = (
        db.execute(select(SystemErrorLog).order_by(SystemErrorLog.created_at.desc()).limit(10))
        .scalars()
        .all()
    )

    fusion_members: list[FusionMemberInfo] = []
    surface_gate: SurfaceGateInfo | None = None
    fusion_path = settings.resolved_fusion_config_path
    if fusion_path is not None:
        fusion_cfg = _load_class_config(fusion_path)
        surface_gate = _surface_gate_info(settings, fusion_cfg.get("surface_gate"))
        for member in fusion_cfg.get("members") or []:
            m_weights = settings._resolve_repo_path(str(member.get("weights", "")))
            m_cfg = _load_class_config(
                settings._resolve_repo_path(str(member.get("classes_config", "")))
            )
            m_present = m_weights.is_file()
            m_sha = _file_sha256(m_weights) if m_present else None
            fusion_members.append(
                FusionMemberInfo(
                    name=str(member.get("name", "")),
                    weights_file=m_weights.name,
                    weights_present=m_present,
                    sha256_verified=bool(m_sha and m_sha == m_cfg.get("weights_sha256")),
                    use_classes=[str(c) for c in member.get("use_classes") or []],
                    min_confidence=member.get("min_confidence"),
                    tta=bool(member.get("tta", False)),
                    single_frame_only=bool(member.get("single_frame_only", False)),
                )
            )

    return ModelInfoResponse(
        fusion_members=fusion_members,
        surface_gate=surface_gate,
        model_id=class_cfg.get("model_id"),
        weights_file=weights_path.name,
        weights_present=present,
        weights_sha256=sha,
        expected_sha256=expected,
        sha256_verified=bool(sha and expected and sha == expected),
        weights_size_bytes=weights_path.stat().st_size if present else None,
        classes=classes,
        default_confidence_threshold=0.35,
        device_preference=settings.vision_device,
        worker_device=hb_value.get("device"),
        worker_state=hb_value.get("state"),
        measured_sessions=int(perf[0] or 0),
        avg_fps=round(float(perf[1]), 2) if perf[1] is not None else None,
        avg_latency_ms=round(float(perf[2]), 2) if perf[2] is not None else None,
        recent_errors=[
            RecentErrorInfo(
                id=e.id,
                component=e.component,
                level=e.level,
                message=sanitize_error_message(e.message) or "",
                created_at=e.created_at,
            )
            for e in errors
        ],
    )
