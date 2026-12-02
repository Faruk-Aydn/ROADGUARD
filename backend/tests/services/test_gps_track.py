"""GPX parsing safety and time-based interpolation."""

from datetime import UTC, datetime

import pytest

from app.core.errors import AppError
from app.services.gps_track import build_track, location_at, parse_gpx


def _gpx(points: list[tuple[str, float, float]]) -> bytes:
    body = "".join(
        f'<trkpt lat="{lat}" lon="{lon}"><time>{t}</time></trkpt>' for t, lat, lon in points
    )
    return (
        '<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        f"<trk><trkseg>{body}</trkseg></trk></gpx>"
    ).encode()


def test_parse_and_interpolate_track_relative_to_video_start() -> None:
    data = _gpx(
        [
            ("2026-12-02T10:00:10Z", 39.9210, 32.8540),
            ("2026-12-02T10:00:00Z", 39.9200, 32.8540),  # unsorted on purpose
            ("2026-12-02T10:01:30Z", 39.9300, 32.8540),  # 80 s gap after 10:00:10
        ]
    )
    fixes = parse_gpx(data)
    assert [f[1] for f in fixes] == [39.92, 39.921, 39.93]

    track = build_track(fixes, datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC))
    assert location_at(track, 5.0) == pytest.approx((39.9205, 32.854))
    assert location_at(track, 0.0) == pytest.approx((39.92, 32.854))
    # Inside an 80 s recording gap -> no invented position.
    assert location_at(track, 40.0) is None
    # Before/after the track (beyond tolerance) -> None.
    assert location_at(track, -5.0) is None
    assert location_at(track, 200.0) is None
    assert location_at(None, 1.0) is None


def test_parse_gpx_rejects_unsafe_or_useless_files() -> None:
    with pytest.raises(AppError):
        parse_gpx(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><gpx/>')
    with pytest.raises(AppError):
        parse_gpx(b"not xml")
    with pytest.raises(AppError):
        parse_gpx(b"<kml></kml>")
    with pytest.raises(AppError, match="zaman damgal"):
        parse_gpx(b'<gpx><trk><trkseg><trkpt lat="1" lon="2"/></trkseg></trk></gpx>')
    with pytest.raises(AppError):
        build_track(
            parse_gpx(_gpx([("2026-12-02T09:00:00Z", 39.9, 32.8)])),
            datetime(2026, 12, 2, 10, 0, tzinfo=UTC),
        )
