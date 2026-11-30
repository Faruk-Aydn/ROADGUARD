"""Streaming upload validation and path-traversal-safe file storage service."""

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from app.core.errors import AppError
from app.models.enums import SourceType

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


@dataclass(frozen=True, slots=True)
class StoredUpload:
    """Metadata of a safely validated and stored upload file."""

    relative_path: str
    absolute_path: Path
    sha256: str
    size_bytes: int
    extension: str
    safe_display_name: str


def _sanitize_display_name(original_filename: str, extension: str) -> str:
    normalized = original_filename.replace("\\", "/")
    leaf = Path(normalized).name
    cleaned = _CONTROL_CHARS_RE.sub("", leaf).strip()
    if not cleaned or cleaned in {".", ".."}:
        return f"upload{extension}"
    return cleaned[:255]


def _matches_magic_bytes(header: bytes, extension: str) -> bool:
    if extension in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if extension == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if extension == ".webp":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    if extension == ".avi":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if extension in {".mp4", ".mov"}:
        return len(header) >= 12 and header[4:8] == b"ftyp"
    if extension == ".mkv":
        return header.startswith(b"\x1a\x45\xdf\xa3")
    return False


def _validate_content_type_header(content_type: str | None, expected_kind: SourceType) -> None:
    if not content_type:
        return
    mime = content_type.split(";", 1)[0].strip().lower()
    if not mime or mime == "application/octet-stream":
        return
    expected_prefix = "image/" if expected_kind == SourceType.IMAGE else "video/"
    if not mime.startswith(expected_prefix):
        raise AppError(
            status_code=415,
            code="UNSUPPORTED_MEDIA_TYPE",
            message=f"Geçersiz MIME türü ({mime}); beklenen tür: {expected_prefix}*.",
        )


class StorageService:
    """Manages secure streaming file uploads and validated storage path resolution."""

    def __init__(
        self,
        storage_root: Path | str,
        *,
        max_image_bytes: int = 20 * 1024 * 1024,
        max_video_bytes: int = 250 * 1024 * 1024,
        min_free_disk_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if max_image_bytes < 1 or max_video_bytes < 1:
            raise ValueError("Upload size limits must be positive.")
        if min_free_disk_bytes < 0:
            raise ValueError("min_free_disk_bytes cannot be negative.")

        self._storage_root = Path(storage_root).resolve()
        self._uploads_root = (self._storage_root / "uploads").resolve()
        self._max_image_bytes = max_image_bytes
        self._max_video_bytes = max_video_bytes
        self._min_free_disk_bytes = min_free_disk_bytes

    @property
    def storage_root(self) -> Path:
        return self._storage_root

    def _validate_extension(self, original_filename: str, expected_kind: SourceType) -> str:
        ext = Path(original_filename.replace("\\", "/")).suffix.lower()
        allowed = IMAGE_EXTENSIONS if expected_kind == SourceType.IMAGE else VIDEO_EXTENSIONS
        if ext not in allowed:
            raise AppError(
                status_code=415,
                code="UNSUPPORTED_MEDIA_TYPE",
                message=f"Desteklenmeyen dosya uzantısı: {ext or '(yok)'}.",
            )
        return ext

    def _ensure_disk_capacity(self) -> None:
        self._uploads_root.mkdir(parents=True, exist_ok=True)
        if self._min_free_disk_bytes <= 0:
            return
        free_bytes = shutil.disk_usage(self._uploads_root).free
        if free_bytes < self._min_free_disk_bytes:
            raise AppError(
                status_code=507,
                code="INSUFFICIENT_STORAGE",
                message="Yeni yükleme için yeterli disk alanı bulunmuyor.",
            )

    def store_upload(
        self,
        source_stream: BinaryIO,
        *,
        original_filename: str,
        source_type: SourceType | str,
        user_id: int,
        session_id: int,
        content_type: str | None = None,
        chunk_size: int = 65536,
    ) -> StoredUpload:
        """Stream-validate, hash, and atomically store an uploaded image or video."""
        try:
            kind = SourceType(source_type)
        except ValueError as exc:
            raise AppError(
                status_code=400,
                code="UNSUPPORTED_SOURCE_TYPE",
                message=f"Geçersiz yükleme kaynak türü: {source_type}.",
            ) from exc

        if kind not in {SourceType.IMAGE, SourceType.VIDEO}:
            raise AppError(
                status_code=400,
                code="UNSUPPORTED_SOURCE_TYPE",
                message="Yalnızca IMAGE veya VIDEO dosyaları yüklenebilir.",
            )

        ext = self._validate_extension(original_filename, kind)
        _validate_content_type_header(content_type, kind)
        max_bytes = self._max_image_bytes if kind == SourceType.IMAGE else self._max_video_bytes

        self._ensure_disk_capacity()

        target_dir = (self._uploads_root / f"u{user_id}" / f"s{session_id}").resolve()
        if not target_dir.is_relative_to(self._uploads_root):
            raise AppError(
                status_code=400,
                code="INVALID_STORAGE_PATH",
                message="Hedef depolama yolu güvenli değil.",
            )
        target_dir.mkdir(parents=True, exist_ok=True)

        final_path = (target_dir / f"{uuid4().hex}{ext}").resolve()
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".upload-",
            suffix=".tmp",
            dir=str(target_dir),
        )
        tmp_path = Path(tmp_name)

        hasher = hashlib.sha256()
        total_bytes = 0
        header_buf = bytearray()

        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                while chunk := source_stream.read(chunk_size):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise AppError(
                            status_code=413,
                            code="FILE_TOO_LARGE",
                            message="Dosya boyutu izin verilen sınırı aşıyor.",
                        )
                    if len(header_buf) < 16:
                        needed = 16 - len(header_buf)
                        header_buf.extend(chunk[:needed])
                    hasher.update(chunk)
                    tmp_file.write(chunk)

            if total_bytes == 0:
                raise AppError(
                    status_code=400,
                    code="EMPTY_FILE",
                    message="Boş dosya yüklenemez.",
                )

            if not _matches_magic_bytes(bytes(header_buf), ext):
                raise AppError(
                    status_code=415,
                    code="INVALID_FILE_SIGNATURE",
                    message="Dosya içeriği bildirilen medya formatıyla eşleşmiyor.",
                )

            os.replace(tmp_path, final_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            try:
                if target_dir.exists() and not any(target_dir.iterdir()):
                    target_dir.rmdir()
            except OSError:
                pass
            raise

        rel_posix = final_path.relative_to(self._storage_root).as_posix()
        return StoredUpload(
            relative_path=rel_posix,
            absolute_path=final_path,
            sha256=hasher.hexdigest(),
            size_bytes=total_bytes,
            extension=ext,
            safe_display_name=_sanitize_display_name(original_filename, ext),
        )

    def resolve_relative_path(self, relative_path: str) -> Path:
        """Resolve a stored relative POSIX path safely inside storage_root."""
        if not relative_path or "\x00" in relative_path or "\\" in relative_path:
            raise AppError(
                status_code=400,
                code="INVALID_STORAGE_PATH",
                message="Geçersiz depolama yolu.",
            )

        raw = Path(relative_path)
        if raw.is_absolute() or ".." in raw.parts:
            raise AppError(
                status_code=400,
                code="INVALID_STORAGE_PATH",
                message="Yol traversal girişimi reddedildi.",
            )

        resolved = (self._storage_root / raw).resolve()
        if not resolved.is_relative_to(self._storage_root):
            raise AppError(
                status_code=400,
                code="INVALID_STORAGE_PATH",
                message="Depolama kök dizini dışına erişim reddedildi.",
            )
        return resolved

    def delete_file(self, relative_path: str) -> bool:
        """Delete a stored file cleanly and prune empty session directory if vacant."""
        target = self.resolve_relative_path(relative_path)
        if not target.is_file():
            return False
        target.unlink()
        parent = target.parent
        try:
            if parent.is_relative_to(self._uploads_root) and parent != self._uploads_root:
                if not any(parent.iterdir()):
                    parent.rmdir()
        except OSError:
            pass
        return True
