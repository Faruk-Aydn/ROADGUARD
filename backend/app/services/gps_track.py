"""GPX track parsing and time-based interpolation for per-detection video locations.

A phone or vehicle logger records a GPX track while the video is filmed. Each detection's
`video_position_ms` is mapped onto that track; positions outside the track or across large
recording gaps get no location instead of an invented one.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any

from app.core.errors import AppError

MAX_GPX_BYTES = 5 * 1024 * 1024
MAX_TRACK_POINTS = 100_000
# Do not interpolate across recording gaps longer than this (seconds).
MAX_INTERPOLATION_GAP_S = 30.0
# Tolerance for detections slightly before the first / after the last fix (seconds).
EDGE_TOLERANCE_S = 2.0

TrackPoint = tuple[float, float, float]  # (offset_seconds_from_video_start, lat, lon)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str) -> datetime:
    value = raw.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def parse_gpx(data: bytes) -> list[tuple[datetime, float, float]]:
    """Return time-sorted (utc_time, lat, lon) fixes from GPX track/route points."""
    if len(data) > MAX_GPX_BYTES:
        raise AppError(status_code=413, code="GPX_TOO_LARGE", message="GPX dosyası 5 MB'ı aşamaz.")
    head = data[:2048].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise AppError(status_code=422, code="GPX_INVALID", message="GPX dosyası DTD içeremez.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise AppError(
            status_code=422, code="GPX_INVALID", message="GPX dosyası okunamadı."
        ) from exc
    if _local(root.tag) != "gpx":
        raise AppError(
            status_code=422, code="GPX_INVALID", message="Geçerli bir GPX dosyası değil."
        )

    fixes: list[tuple[datetime, float, float]] = []
    for el in root.iter():
        if _local(el.tag) not in {"trkpt", "rtept"}:
            continue
        time_el = next((c for c in el if _local(c.tag) == "time" and c.text), None)
        if time_el is None:
            continue
        try:
            lat, lon = float(el.attrib["lat"]), float(el.attrib["lon"])
            when = _parse_time(time_el.text or "")
        except (KeyError, ValueError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            continue
        fixes.append((when, lat, lon))
        if len(fixes) > MAX_TRACK_POINTS:
            raise AppError(
                status_code=422,
                code="GPX_TOO_MANY_POINTS",
                message="GPX izi çok fazla nokta içeriyor.",
            )
    if len(fixes) < 1:
        raise AppError(
            status_code=422,
            code="GPX_NO_TIMED_POINTS",
            message="GPX dosyasında zaman damgalı konum noktası bulunamadı.",
        )
    fixes.sort(key=lambda f: f[0])
    return fixes


def build_track(
    fixes: list[tuple[datetime, float, float]], video_started_at: datetime | None
) -> list[TrackPoint]:
    """Convert absolute fixes to offsets (seconds) relative to the video start."""
    start = video_started_at or fixes[0][0]
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    track = [((t - start).total_seconds(), lat, lon) for t, lat, lon in fixes]
    if track[-1][0] < -EDGE_TOLERANCE_S:
        raise AppError(
            status_code=422,
            code="GPX_TIME_MISMATCH",
            message="GPX izi videonun başlangıç zamanından önce bitiyor.",
        )
    return track


def location_at(track: list[Any] | None, offset_s: float) -> tuple[float, float] | None:
    """Interpolate the position at `offset_s`; None when the track does not cover it."""
    if not track:
        return None
    points = [(float(p[0]), float(p[1]), float(p[2])) for p in track]
    first, last = points[0], points[-1]
    if offset_s < first[0] - EDGE_TOLERANCE_S or offset_s > last[0] + EDGE_TOLERANCE_S:
        return None
    if offset_s <= first[0]:
        return first[1], first[2]
    if offset_s >= last[0]:
        return last[1], last[2]
    lo, hi = 0, len(points) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if points[mid][0] <= offset_s:
            lo = mid
        else:
            hi = mid
    t0, lat0, lon0 = points[lo]
    t1, lat1, lon1 = points[hi]
    span = t1 - t0
    if span <= 0:
        return lat0, lon0
    if span > MAX_INTERPOLATION_GAP_S:
        # Only accept fixes very close to a real sample inside a long gap.
        if offset_s - t0 <= EDGE_TOLERANCE_S:
            return lat0, lon0
        if t1 - offset_s <= EDGE_TOLERANCE_S:
            return lat1, lon1
        return None
    ratio = (offset_s - t0) / span
    lat = lat0 + (lat1 - lat0) * ratio
    lon = lon0 + (lon1 - lon0) * ratio
    return (lat, lon) if math.isfinite(lat) and math.isfinite(lon) else None
