"""Unit tests for coordinate validation, EXIF GPS extraction, and haversine distance."""

from pathlib import Path

import pytest
from PIL import Image

from app.core.errors import AppError
from app.services.geo import extract_exif_gps, haversine_m, validate_coordinate_pair


def test_validate_coordinate_pair_rules() -> None:
    assert validate_coordinate_pair(None, None) is None
    assert validate_coordinate_pair(41.0, 29.0) == (41.0, 29.0)
    for lat, lon in [(41.0, None), (None, 29.0), (91.0, 29.0), (41.0, 181.0), (0.0, 0.0)]:
        with pytest.raises(AppError):
            validate_coordinate_pair(lat, lon)
    with pytest.raises(AppError):
        validate_coordinate_pair(float("nan"), 29.0)


def test_haversine_known_distance() -> None:
    # One degree of latitude on a 6371 km sphere is ~111.195 km.
    assert haversine_m(39.0, 32.0, 40.0, 32.0) == pytest.approx(111_195, rel=1e-4)
    assert haversine_m(41.0, 29.0, 41.0, 29.0) == 0.0


def _jpeg_with_gps(path: Path, lat_dms, lat_ref: str, lon_dms, lon_ref: str) -> None:  # noqa: ANN001
    img = Image.new("RGB", (32, 32), (120, 120, 120))
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = lat_ref, lat_dms, lon_ref, lon_dms
    img.save(path, "JPEG", exif=exif)


def test_extract_exif_gps_reads_dms_and_hemisphere(tmp_path: Path) -> None:
    north_east = tmp_path / "ne.jpg"
    _jpeg_with_gps(north_east, (39.0, 55.0, 15.0), "N", (32.0, 51.0, 0.0), "E")
    lat, lon = extract_exif_gps(north_east)  # type: ignore[misc]
    assert lat == pytest.approx(39.920833, abs=1e-5)
    assert lon == pytest.approx(32.85, abs=1e-5)

    south_west = tmp_path / "sw.jpg"
    _jpeg_with_gps(south_west, (33.0, 52.0, 0.0), "S", (151.0, 12.0, 0.0), "W")
    lat2, lon2 = extract_exif_gps(south_west)  # type: ignore[misc]
    assert lat2 < 0 and lon2 < 0


def test_extract_exif_gps_absent_or_corrupt_returns_none(tmp_path: Path) -> None:
    plain = tmp_path / "plain.jpg"
    Image.new("RGB", (8, 8)).save(plain, "JPEG")
    assert extract_exif_gps(plain) is None

    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    assert extract_exif_gps(broken) is None
