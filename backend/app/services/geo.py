"""Location helpers: coordinate validation, image EXIF GPS extraction, and nearby recurrence."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.detection import Detection
from app.models.enums import DetectionStatus

logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_000.0
_GPS_IFD = 0x8825


def validate_coordinate_pair(
    latitude: float | None, longitude: float | None
) -> tuple[float, float] | None:
    """Return a validated (lat, lon) pair, None when both are absent, or raise 422."""
    if latitude is None and longitude is None:
        return None
    if latitude is None or longitude is None:
        raise AppError(
            status_code=422,
            code="INCOMPLETE_COORDINATES",
            message="Enlem ve boylam birlikte girilmelidir.",
        )
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        raise AppError(status_code=422, code="INVALID_COORDINATES", message="Geçersiz koordinat.")
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise AppError(
            status_code=422,
            code="INVALID_COORDINATES",
            message="Enlem [-90, 90], boylam [-180, 180] aralığında olmalıdır.",
        )
    if latitude == 0.0 and longitude == 0.0:
        raise AppError(
            status_code=422,
            code="INVALID_COORDINATES",
            message="(0, 0) koordinatı geçerli bir konum olarak kabul edilmez.",
        )
    return float(latitude), float(longitude)


def _dms_to_degrees(dms: tuple, ref: str) -> float:  # type: ignore[type-arg]
    degrees, minutes, seconds = (float(v) for v in dms)
    value = degrees + minutes / 60.0 + seconds / 3600.0
    return -value if ref.upper() in {"S", "W"} else value


def extract_exif_gps(image_path: Path) -> tuple[float, float] | None:
    """Read GPS coordinates from JPEG/TIFF EXIF; return None when absent or malformed."""
    try:
        from PIL import Image  # Pillow ships with the ultralytics/vision stack.

        with Image.open(image_path) as img:
            gps = img.getexif().get_ifd(_GPS_IFD)
        if not gps:
            return None
        lat_ref, lat_dms, lon_ref, lon_dms = gps.get(1), gps.get(2), gps.get(3), gps.get(4)
        if not (lat_ref and lat_dms and lon_ref and lon_dms):
            return None
        lat = _dms_to_degrees(lat_dms, str(lat_ref))
        lon = _dms_to_degrees(lon_dms, str(lon_ref))
        return validate_coordinate_pair(lat, lon)
    except AppError:
        return None
    except Exception as exc:  # noqa: BLE001 - EXIF parsing must never fail an upload.
        logger.info("EXIF GPS could not be read: %s", type(exc).__name__)
        return None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def count_nearby_detections(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    radius_m: float,
    window_days: int,
    reference_time: datetime,
    exclude_session_id: int | None,
) -> int:
    """Count prior valid detections within `radius_m` and `window_days` from other sessions."""
    dlat = math.degrees(radius_m / EARTH_RADIUS_M)
    cos_lat = max(math.cos(math.radians(latitude)), 1e-6)
    dlon = math.degrees(radius_m / (EARTH_RADIUS_M * cos_lat))
    conditions = [
        Detection.latitude.between(latitude - dlat, latitude + dlat),
        Detection.longitude.between(longitude - dlon, longitude + dlon),
        Detection.detected_at >= reference_time - timedelta(days=window_days),
        Detection.detected_at <= reference_time,
        Detection.status != DetectionStatus.INVALID.value,
    ]
    if exclude_session_id is not None:
        conditions.append(
            func.coalesce(Detection.session_id, -1) != exclude_session_id,
        )
    rows = db.execute(select(Detection.latitude, Detection.longitude).where(*conditions)).all()
    return sum(1 for lat, lon in rows if haversine_m(latitude, longitude, lat, lon) <= radius_m)
