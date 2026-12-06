"""Live GPS ingest from the phone (GPSLogger custom URL) and GPS status for the live page.

`/gps/ingest` is called by a phone app, not the browser: no session cookie, so it is
authenticated by the shared GPS_INGEST_TOKEN (constant-time compare) and is CSRF-exempt by
construction (the CSRF middleware only guards cookie-authenticated requests). GET and POST
(query, form or JSON body) are accepted because logger apps differ.
"""

from __future__ import annotations

import hmac
import math
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db, get_settings_dep
from app.core.config import Settings
from app.core.errors import AppError
from app.models.user import User
from app.services import live_gps

router = APIRouter()


class GpsIngestResponse(BaseModel):
    ok: bool
    recorded_at: datetime


class GpsFixInfo(BaseModel):
    recorded_at: datetime
    latitude: float
    longitude: float
    accuracy_m: float | None
    speed_mps: float | None


class GpsStatusResponse(BaseModel):
    configured: bool
    last_fix: GpsFixInfo | None
    age_s: float | None
    fixes_last_minute: int


def _float(params: dict[str, Any], *names: str) -> float | None:
    for name in names:
        raw = params.get(name)
        if raw in (None, ""):
            continue
        try:
            value = float(str(raw).replace(",", "."))
        except ValueError:
            continue
        if math.isfinite(value):
            return value
    return None


def _phone_time(params: dict[str, Any]) -> datetime | None:
    epoch = _float(params, "timestamp", "ts")
    if epoch is not None:
        if epoch > 1e11:  # milliseconds
            epoch /= 1000.0
        try:
            return datetime.fromtimestamp(epoch, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    raw = params.get("time")
    if raw:
        try:
            parsed = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


async def _params(request: Request) -> dict[str, Any]:
    params: dict[str, Any] = dict(request.query_params)
    if request.method == "POST":
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            body = await request.json()
            if isinstance(body, dict):
                params.update(body)
        elif "form" in ctype:
            params.update(dict(await request.form()))
    return params


@router.api_route("/ingest", methods=["GET", "POST"], response_model=GpsIngestResponse)
async def ingest_fix(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> GpsIngestResponse:
    expected = (settings.gps_ingest_token or "").strip()
    if not expected:
        raise AppError(
            status_code=404,
            code="GPS_INGEST_DISABLED",
            message="Canlı GPS kapalı. .env dosyasında GPS_INGEST_TOKEN tanımlayın.",
        )
    params = await _params(request)
    token = str(params.get("token") or request.headers.get("X-GPS-Token") or "")
    if not hmac.compare_digest(token.encode(), expected.encode()):
        raise AppError(status_code=401, code="GPS_TOKEN_INVALID", message="GPS token geçersiz.")

    lat = _float(params, "lat", "latitude")
    lon = _float(params, "lon", "lng", "longitude")
    if lat is None or lon is None or not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        raise AppError(status_code=422, code="GPS_FIX_INVALID", message="Geçersiz konum.")
    if lat == 0 and lon == 0:  # common "no fix yet" placeholder
        raise AppError(status_code=422, code="GPS_FIX_INVALID", message="Konum henüz yok.")
    accuracy = _float(params, "acc", "accuracy")
    speed = _float(params, "spd", "speed")

    received = datetime.now(UTC)
    fix = live_gps.record_fix(
        db,
        latitude=lat,
        longitude=lon,
        recorded_at=live_gps.fix_time(_phone_time(params), received),
        accuracy_m=accuracy if accuracy is not None and accuracy >= 0 else None,
        speed_mps=speed if speed is not None and speed >= 0 else None,
    )
    return GpsIngestResponse(ok=True, recorded_at=fix.recorded_at)


@router.get("/status", response_model=GpsStatusResponse)
def gps_status(
    _user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> GpsStatusResponse:
    info = live_gps.status(db)
    return GpsStatusResponse(configured=bool((settings.gps_ingest_token or "").strip()), **info)
