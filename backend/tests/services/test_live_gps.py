"""Pure live-GPS lookup and stream URL validation (no database)."""

from datetime import UTC, datetime, timedelta

import pytest

from app.core.errors import AppError
from app.services.live_gps import Fix, fix_time, locate
from app.services.stream_url import stream_url_from_source_name, validate_stream_url

T0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=UTC)


def _fix(dt_s: float, lat: float, lon: float) -> Fix:
    return Fix((T0 + timedelta(seconds=dt_s)).timestamp(), lat, lon)


def test_locate_interpolates_between_close_fixes() -> None:
    fixes = [_fix(0, 41.0, 29.0), _fix(2, 41.002, 29.004)]
    lat, lon = locate(fixes, T0 + timedelta(seconds=1))
    assert lat == pytest.approx(41.001) and lon == pytest.approx(29.002)
    assert locate(fixes, T0) == (41.0, 29.0)


def test_locate_uses_nearest_fix_only_when_recent() -> None:
    fixes = [_fix(0, 41.0, 29.0), _fix(60, 41.1, 29.1)]  # 60 s gap: no interpolation
    assert locate(fixes, T0 + timedelta(seconds=3)) == (41.0, 29.0)
    assert locate(fixes, T0 + timedelta(seconds=30)) is None
    assert locate(fixes, T0 - timedelta(seconds=20)) is None
    assert locate([], T0) is None


def test_fix_time_falls_back_to_server_clock_on_large_skew() -> None:
    received = T0
    assert fix_time(T0 - timedelta(seconds=1), received) == T0 - timedelta(seconds=1)
    assert fix_time(T0 - timedelta(hours=3), received) == received
    assert fix_time(None, received) == received


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.43.1:8080/video",
        "rtsp://10.0.0.5:8554/live",
        "https://172.20.10.1:8080/video",
        "http://127.0.0.1:8080/video",
    ],
)
def test_stream_url_accepts_local_network(url: str) -> None:
    assert validate_stream_url(f"  {url} ") == url
    assert stream_url_from_source_name(f"stream:{url}") == url


@pytest.mark.parametrize(
    "url",
    [
        "http://8.8.8.8/video",
        "http://example.com/video",
        "file:///etc/passwd",
        "http://user:pw@192.168.1.2:8080/video",
        "ftp://192.168.1.2/x",
        "",
    ],
)
def test_stream_url_rejects_non_local_or_unsafe(url: str) -> None:
    with pytest.raises(AppError) as exc:
        validate_stream_url(url)
    assert exc.value.status_code == 422


def test_camera_source_names_are_not_streams() -> None:
    assert stream_url_from_source_name("camera:0") is None
