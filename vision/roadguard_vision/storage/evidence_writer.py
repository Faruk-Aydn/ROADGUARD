"""Atomic, path-traversal-safe JPEG evidence writer for road damage events."""

import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from roadguard_vision.errors import EvidenceWriteError

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True, slots=True)
class EvidencePaths:
    """Portable relative POSIX paths of stored evidence files under EvidenceWriter root."""

    original_rel_path: str
    annotated_rel_path: str
    thumbnail_rel_path: str


class EvidenceWriter:
    """Writes original, annotated, and thumbnail JPEG evidence files atomically."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        jpeg_quality: int = 90,
        thumbnail_max_width: int = 320,
    ) -> None:
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be between 1 and 100.")
        if thumbnail_max_width < 32:
            raise ValueError("thumbnail_max_width must be >= 32.")

        self._root_dir = Path(root_dir).resolve()
        self._jpeg_quality = jpeg_quality
        self._thumbnail_max_width = thumbnail_max_width

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    def _validate_event_key(self, event_key: str) -> str:
        key = event_key.strip()
        if not key or ".." in key or "/" in key or "\\" in key or key.startswith("."):
            raise EvidenceWriteError(f"Geçersiz kanıt olay anahtarı: {event_key!r}")
        if not _SAFE_KEY_RE.match(key):
            raise EvidenceWriteError(f"Kanıt olay anahtarı güvenli değil: {event_key!r}")
        return key

    def _encode_jpeg(self, image: np.ndarray, label: str) -> bytes:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            raise EvidenceWriteError(f"Geçersiz veya boş {label} görüntüsü kodlanamadı.")

        ok, buffer = cv2.imencode(
            ".jpg",
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok or buffer is None:
            raise EvidenceWriteError(f"{label} görüntüsü JPEG formatında kodlanamadı.")
        return buffer.tobytes()

    def _build_thumbnail(self, annotated_image: np.ndarray) -> np.ndarray:
        if (
            annotated_image is None
            or not isinstance(annotated_image, np.ndarray)
            or annotated_image.size == 0
            or annotated_image.ndim < 2
        ):
            raise EvidenceWriteError("Thumbnail oluşturmak için işaretlenmiş görüntü geçersiz.")

        height, width = annotated_image.shape[:2]
        if width <= self._thumbnail_max_width:
            return annotated_image

        scale = self._thumbnail_max_width / float(width)
        target_height = max(1, int(round(height * scale)))
        return cv2.resize(
            annotated_image,
            (self._thumbnail_max_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    def _resolve_safe_path(self, day_dir: Path, filename: str) -> Path:
        target = (day_dir / filename).resolve()
        if not target.is_relative_to(self._root_dir):
            raise EvidenceWriteError("Kanıt dosya yolu kök dizin dışına çıkamaz.")
        return target

    def write(
        self,
        event_key: str,
        original_image: np.ndarray,
        annotated_image: np.ndarray,
        *,
        captured_at_utc: datetime | None = None,
    ) -> EvidencePaths:
        """Persist original, annotated, and thumbnail JPEGs atomically without partial leftovers."""
        safe_key = self._validate_event_key(event_key)
        ts = (captured_at_utc or datetime.now(UTC)).astimezone(UTC)
        day_dir = (self._root_dir / ts.strftime("%Y-%m-%d")).resolve()
        if not day_dir.is_relative_to(self._root_dir):
            raise EvidenceWriteError("Kanıt alt dizini kök dizin dışına çıkamaz.")

        # Encode everything before touching disk so invalid inputs fail fast cleanly.
        orig_bytes = self._encode_jpeg(original_image, "orijinal")
        ann_bytes = self._encode_jpeg(annotated_image, "işaretlenmiş")
        thumb_img = self._build_thumbnail(annotated_image)
        thumb_bytes = self._encode_jpeg(thumb_img, "thumbnail")
        del thumb_img

        uid = uuid.uuid4().hex[:8]
        orig_path = self._resolve_safe_path(day_dir, f"{safe_key}_{uid}_orig.jpg")
        ann_path = self._resolve_safe_path(day_dir, f"{safe_key}_{uid}_annotated.jpg")
        thumb_path = self._resolve_safe_path(day_dir, f"{safe_key}_{uid}_thumb.jpg")

        try:
            day_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EvidenceWriteError(f"Kanıt dizini oluşturulamadı: {day_dir}") from exc

        temp_paths: list[Path] = []
        committed_paths: list[Path] = []

        try:
            staged: list[tuple[Path, Path]] = []
            for final_path, payload in (
                (orig_path, orig_bytes),
                (ann_path, ann_bytes),
                (thumb_path, thumb_bytes),
            ):
                fd, raw_tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".jpg", dir=str(day_dir))
                tmp_path = Path(raw_tmp)
                temp_paths.append(tmp_path)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                staged.append((tmp_path, final_path))

            for tmp_path, final_path in staged:
                os.replace(tmp_path, final_path)
                committed_paths.append(final_path)
                temp_paths.remove(tmp_path)
        except OSError as exc:
            for path in (*temp_paths, *committed_paths):
                path.unlink(missing_ok=True)
            raise EvidenceWriteError("Kanıt görselleri diske atomik olarak yazılamadı.") from exc

        return EvidencePaths(
            original_rel_path=orig_path.relative_to(self._root_dir).as_posix(),
            annotated_rel_path=ann_path.relative_to(self._root_dir).as_posix(),
            thumbnail_rel_path=thumb_path.relative_to(self._root_dir).as_posix(),
        )
