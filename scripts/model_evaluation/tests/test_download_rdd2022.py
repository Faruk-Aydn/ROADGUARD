"""Unit tests for A6.2.2 resilient RDD2022 downloader and safe ZIP extractor."""

from __future__ import annotations

import hashlib
import zipfile
from collections import namedtuple
from pathlib import Path

import pytest

from scripts.model_evaluation.download_rdd2022 import (
    compute_md5_and_size,
    download_file_with_resume,
    ensure_safe_target_root,
    extract_nested_country_zips,
    safe_extract_zip,
    verify_zip_integrity,
)

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def test_ensure_safe_target_root_blocks_onedrive_and_low_disk(tmp_path: Path) -> None:
    onedrive_dir = tmp_path / "OneDrive" / "RoadGuardData"
    with pytest.raises(ValueError, match="OneDrive"):
        ensure_safe_target_root(onedrive_dir)

    local_dir = tmp_path / "RoadGuardData" / "RDD2022"
    low_space = lambda _p: _DiskUsage(
        total=500 * 1024**3, used=470 * 1024**3, free=30 * 1024**3
    )
    with pytest.raises(RuntimeError, match="Yetersiz disk"):
        ensure_safe_target_root(local_dir, min_free_gb=60.0, disk_usage_fn=low_space)

    enough_space = lambda _p: _DiskUsage(
        total=500 * 1024**3, used=390 * 1024**3, free=110 * 1024**3
    )
    info = ensure_safe_target_root(
        local_dir, min_free_gb=60.0, disk_usage_fn=enough_space
    )
    assert info["outside_onedrive"] is True
    assert info["free_gb"] == 110.0


def test_safe_extract_zip_rejects_traversal_and_corrupt_crc_and_tracks_counts(
    tmp_path: Path,
) -> None:
    # 1. Valid archive with RDD2022 country structure
    valid_zip = tmp_path / "valid.zip"
    with zipfile.ZipFile(valid_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("RDD2022/Japan/train/images/jp1.jpg", b"FAKEJPG")
        zf.writestr("RDD2022/Japan/train/annotations/xmls/jp1.xml", b"<annotation/>")
        zf.writestr("RDD2022/Japan/test/images/jp_t1.jpg", b"TESTJPG")

    extract_dir = tmp_path / "extracted"
    stats = safe_extract_zip(valid_zip, extract_dir)
    assert stats["zip_integrity"]["crc_test_passed"] is True
    assert stats["total_files"] == 3
    assert stats["image_files"] == 2
    assert stats["xml_files"] == 1
    assert stats["by_country_and_split"] == {"Japan:test": 1, "Japan:train": 2}
    # Original archive preserved
    assert valid_zip.is_file()

    # Re-running with identical files skips safely; conflicting different size raises FileExistsError
    rerun = safe_extract_zip(valid_zip, extract_dir)
    assert rerun["reused_identical_files"] == 3
    assert rerun["extracted_new_files"] == 0

    (extract_dir / "RDD2022/Japan/train/images/jp1.jpg").write_bytes(b"TAMPERED_LEN")
    with pytest.raises(FileExistsError):
        safe_extract_zip(valid_zip, extract_dir)

    # 2. Path traversal entry must be rejected
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.txt", b"escape")
    with pytest.raises(ValueError, match="Path traversal"):
        safe_extract_zip(evil_zip, tmp_path / "evil_out")

    # 3. Corrupt CRC entry must fail verify_zip_integrity
    bad_crc_zip = tmp_path / "bad_crc.zip"
    with zipfile.ZipFile(bad_crc_zip, "w") as zf:
        zf.writestr("hello.txt", b"hello roadguard!")
    raw = bytearray(bad_crc_zip.read_bytes())
    idx = raw.rfind(b"hello roadguard!")
    raw[idx] ^= 0xFF
    bad_crc_zip.write_bytes(bytes(raw))
    with pytest.raises(zipfile.BadZipFile):
        verify_zip_integrity(bad_crc_zip)


def test_download_file_already_verified_and_md5_guard(tmp_path: Path) -> None:
    payload = b"roadguard-verified-payload"
    expected_md5 = hashlib.md5(payload).hexdigest()
    dest = tmp_path / "sample.zip"
    dest.write_bytes(payload)

    md5_hex, size_val = compute_md5_and_size(dest)
    assert md5_hex == expected_md5
    assert size_val == len(payload)

    res = download_file_with_resume(
        "http://unused.invalid/file",
        dest,
        expected_size=len(payload),
        expected_md5=expected_md5,
    )
    assert res["status"] == "already_verified"

    with pytest.raises(FileExistsError):
        download_file_with_resume(
            "http://unused.invalid/file",
            dest,
            expected_size=len(payload),
            expected_md5="0" * 32,
        )


def test_extract_nested_country_zips_unpacks_and_moves_inner_archives(
    tmp_path: Path,
) -> None:
    extract_dir = tmp_path / "extracted"
    inner_dir = extract_dir / "RDD2022"
    inner_dir.mkdir(parents=True)
    inner_zip = inner_dir / "Japan.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.writestr("Japan/train/images/jp1.jpg", b"JPG1")
        zf.writestr("Japan/train/annotations/xmls/jp1.xml", b"<annotation/>")

    raw_countries = tmp_path / "raw" / "countries"
    res = extract_nested_country_zips(extract_dir, raw_countries)
    assert res["nested_zip_count"] == 1
    assert res["image_files"] == 1
    assert res["xml_files"] == 1
    assert res["by_country_and_split"] == {"Japan:train": 2}
    assert (inner_dir / "Japan" / "train" / "images" / "jp1.jpg").is_file()
    assert not inner_zip.exists()
    assert (raw_countries / "Japan.zip").is_file()
