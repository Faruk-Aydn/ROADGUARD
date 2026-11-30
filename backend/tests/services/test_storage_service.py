"""Unit tests for streaming upload validation and path-traversal-safe StorageService."""

import hashlib
import io
from pathlib import Path

import pytest

from app.core.errors import AppError
from app.models.enums import SourceType
from app.services.storage_service import StorageService

_PNG_HEADER = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\x00" * 64
_MP4_HEADER = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64


def test_store_valid_image_and_video_computes_sha256_and_uuid_posix_path(
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)

    stored_img = storage.store_upload(
        io.BytesIO(_PNG_HEADER),
        original_filename=r"C:\fakepath\yol hasari\..\..\cukur.png",
        source_type=SourceType.IMAGE,
        user_id=7,
        session_id=42,
        content_type="image/png",
    )

    assert stored_img.sha256 == hashlib.sha256(_PNG_HEADER).hexdigest()
    assert stored_img.size_bytes == len(_PNG_HEADER)
    assert stored_img.extension == ".png"
    assert stored_img.safe_display_name == "cukur.png"
    assert stored_img.relative_path.startswith("uploads/u7/s42/")
    assert stored_img.relative_path.endswith(".png")
    assert "\\" not in stored_img.relative_path
    assert "cukur" not in stored_img.relative_path
    assert stored_img.absolute_path.is_file()

    stored_vid = storage.store_upload(
        io.BytesIO(_MP4_HEADER),
        original_filename="cadde_kayit.MP4",
        source_type="VIDEO",
        user_id=7,
        session_id=43,
        content_type="video/mp4",
    )
    assert stored_vid.extension == ".mp4"
    assert stored_vid.sha256 == hashlib.sha256(_MP4_HEADER).hexdigest()
    assert stored_vid.absolute_path.is_file()


def test_store_upload_enforces_streaming_size_limit_and_cleans_temp(tmp_path: Path) -> None:
    storage = StorageService(
        tmp_path / "storage",
        max_image_bytes=64,
        min_free_disk_bytes=0,
    )
    oversized = _PNG_HEADER + b"A" * 200

    with pytest.raises(AppError) as exc_info:
        storage.store_upload(
            io.BytesIO(oversized),
            original_filename="big.png",
            source_type=SourceType.IMAGE,
            user_id=1,
            session_id=10,
            chunk_size=16,
        )
    assert exc_info.value.status_code == 413
    assert exc_info.value.code == "FILE_TOO_LARGE"
    assert [p for p in (tmp_path / "storage").rglob("*") if p.is_file()] == []
    assert not (tmp_path / "storage" / "uploads" / "u1" / "s10").exists()


def test_store_upload_rejects_invalid_extension_spoofed_magic_and_empty_file(
    tmp_path: Path,
) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)

    # Unsupported extension
    with pytest.raises(AppError) as exc_ext:
        storage.store_upload(
            io.BytesIO(b"hello"),
            original_filename="payload.exe",
            source_type=SourceType.IMAGE,
            user_id=1,
            session_id=1,
        )
    assert exc_ext.value.status_code == 415

    # Spoofed magic bytes (text inside .png)
    with pytest.raises(AppError) as exc_magic:
        storage.store_upload(
            io.BytesIO(b"not-really-a-png-file"),
            original_filename="fake.png",
            source_type=SourceType.IMAGE,
            user_id=1,
            session_id=2,
            content_type="image/png",
        )
    assert exc_magic.value.status_code == 415
    assert exc_magic.value.code == "INVALID_FILE_SIGNATURE"

    # Empty stream
    with pytest.raises(AppError) as exc_empty:
        storage.store_upload(
            io.BytesIO(b""),
            original_filename="empty.png",
            source_type=SourceType.IMAGE,
            user_id=1,
            session_id=3,
        )
    assert exc_empty.value.status_code == 400
    assert exc_empty.value.code == "EMPTY_FILE"


def test_storage_supports_turkish_unicode_root_and_blocks_path_traversal(
    tmp_path: Path,
) -> None:
    unicode_root = tmp_path / "yol_hasarı_depolama_çöşü"
    storage = StorageService(unicode_root, min_free_disk_bytes=0)

    stored = storage.store_upload(
        io.BytesIO(_PNG_HEADER),
        original_filename="çukur_örnek_görüntü.png",
        source_type=SourceType.IMAGE,
        user_id=3,
        session_id=9,
    )
    resolved = storage.resolve_relative_path(stored.relative_path)
    assert resolved == stored.absolute_path
    assert resolved.read_bytes() == _PNG_HEADER

    for bad_path in (
        "",
        "../secret.txt",
        "uploads/../../secret.txt",
        "/etc/passwd",
        r"uploads\u3\s9\file.png",
        "uploads/a\x00b.png",
    ):
        with pytest.raises(AppError) as exc_info:
            storage.resolve_relative_path(bad_path)
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "INVALID_STORAGE_PATH"

    assert storage.delete_file(stored.relative_path) is True
    assert not resolved.exists()
