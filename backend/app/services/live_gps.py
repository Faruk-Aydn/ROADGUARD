"""Live GPS from the phone (in-vehicle sessions): store fixes, locate detections by time.

The phone (GPSLogger "log to custom URL") pushes a fix every second. A camera detection is
located at its `detected_at` time: linear interpolation between the surrounding fixes when
they are close in time, otherwise the nearest fix if it is recent enough. Never invents a
position across a long GPS gap (tunnel, app stopped): such detections stay unlocated.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.gps_fix import GpsFix

# Interpolate only between fixes at most this far apart (seconds).
MAX_INTERPOLATION_GAP_S = 10.0
# Otherwise accept the nearest fix if it is within this many seconds of the detection.
MAX_NEAREST_S = 5.0
# Fixes worse than this are ignored for locating detections (metres).
MAX_ACCURACY_M = 50.0
# Phone time is trusted when it is within this skew of the server clock, else receive time.
MAX_CLOCK_SKEW_S = 120.0


@dataclass(frozen=True, slots=True)
class Fix:
    t: float  # unix seconds
    lat: float
    lon: float


def fix_time(phone_time: datetime | None, received_at: datetime) -> datetime:
    """The fix's own timestamp unless missing or implausibly far from the server clock."""
    if phone_time is None:
        return received_at
    if phone_time.tzinfo is None:
        phone_time = phone_time.replace(tzinfo=UTC)
    if abs((phone_time - received_at).total_seconds()) > MAX_CLOCK_SKEW_S:
        return received_at
    return phone_time


def record_fix(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    recorded_at: datetime,
    accuracy_m: float | None = None,
    speed_mps: float | None = None,
) -> GpsFix:
    fix = GpsFix(
        recorded_at=recorded_at,
        latitude=latitude,
        longitude=longitude,
        accuracy_m=accuracy_m,
        speed_mps=speed_mps,
    )
    db.add(fix)
    db.commit()
    db.refresh(fix)
    return fix


def load_fixes(db: Session, start: datetime, end: datetime) -> list[Fix]:
    """Usable fixes in [start - margin, end + margin], time-sorted."""
    margin = timedelta(seconds=MAX_INTERPOLATION_GAP_S)
    rows = db.execute(
        select(GpsFix.recorded_at, GpsFix.latitude, GpsFix.longitude)
        .where(
            GpsFix.recorded_at >= start - margin,
            GpsFix.recorded_at <= end + margin,
            (GpsFix.accuracy_m.is_(None)) | (GpsFix.accuracy_m <= MAX_ACCURACY_M),
        )
        .order_by(GpsFix.recorded_at)
    ).all()
    return [Fix(r[0].timestamp(), float(r[1]), float(r[2])) for r in rows]


def locate(fixes: list[Fix], at: datetime) -> tuple[float, float] | None:
    """Position at `at` from time-sorted fixes, or None if GPS did not cover that moment."""
    if not fixes:
        return None
    t = at.timestamp()
    times = [f.t for f in fixes]
    i = bisect_left(times, t)
    before = fixes[i - 1] if i > 0 else None
    after = fixes[i] if i < len(fixes) else None
    if after is not None and after.t == t:
        return after.lat, after.lon
    if before and after and after.t - before.t <= MAX_INTERPOLATION_GAP_S:
        w = (t - before.t) / (after.t - before.t)
        return (
            before.lat + (after.lat - before.lat) * w,
            before.lon + (after.lon - before.lon) * w,
        )
    nearest = min((f for f in (before, after) if f is not None), key=lambda f: abs(f.t - t))
    if abs(nearest.t - t) <= MAX_NEAREST_S:
        return nearest.lat, nearest.lon
    return None


def status(db: Session, now: datetime | None = None) -> dict[str, object]:
    now = now or datetime.now(UTC)
    last = db.execute(
        select(GpsFix).order_by(GpsFix.recorded_at.desc()).limit(1)
    ).scalar_one_or_none()
    recent = int(
        db.execute(
            select(func.count(GpsFix.id)).where(GpsFix.received_at >= now - timedelta(seconds=60))
        ).scalar_one()
    )
    if last is None:
        return {"last_fix": None, "age_s": None, "fixes_last_minute": recent}
    return {
        "last_fix": {
            "recorded_at": last.recorded_at,
            "latitude": last.latitude,
            "longitude": last.longitude,
            "accuracy_m": last.accuracy_m,
            "speed_mps": last.speed_mps,
        },
        "age_s": max(0.0, (now - last.recorded_at).total_seconds()),
        "fixes_last_minute": recent,
    }
