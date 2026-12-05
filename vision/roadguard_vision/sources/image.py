"""Single image frame source using OpenCV."""

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.types import FramePacket, SourceType


def _resize_if_needed(
    frame: cv2.typing.MatLike,
    target_width: int | None,
    target_height: int | None,
) -> cv2.typing.MatLike:
    if target_width is None or target_height is None:
        return frame
    height, width = frame.shape[:2]
    if width == target_width and height == target_height:
        return frame
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


class ImageSource(FrameSource):
    """Reads a single road image from disk and yields one FramePacket."""

    def __init__(
        self,
        path: Path | str,
        *,
        target_width: int | None = None,
        target_height: int | None = None,
        is_demo: bool = False,
    ) -> None:
        self._path = Path(path)
        self._is_demo = is_demo
        self._target_width = target_width
        self._target_height = target_height
        self._image: cv2.typing.MatLike | None = None
        self._consumed = False
        self._is_open = False

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def source_type(self) -> SourceType:
        return SourceType.DEMO if self._is_demo else SourceType.IMAGE

    @property
    def is_single_frame(self) -> bool:
        return True

    @property
    def source_name(self) -> str:
        return self._path.name

    def open(self) -> None:
        if not self._path.is_file():
            raise SourceOpenError(f"Görüntü dosyası bulunamadı: {self._path}")

        try:
            raw_bytes = np.fromfile(str(self._path), dtype=np.uint8)
        except OSError as exc:
            raise SourceOpenError(f"Görüntü dosyası okunamadı: {self._path}") from exc

        if raw_bytes.size == 0:
            raise SourceOpenError(f"Görüntü dosyası boş veya bozuk: {self._path}")

        try:
            image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise SourceOpenError(f"Görüntü dosyası çözümlenemedi: {self._path}") from exc

        if image is None or image.size == 0:
            raise SourceOpenError(f"Görüntü dosyası okunamadı veya bozuk: {self._path}")

        self._image = _resize_if_needed(image, self._target_width, self._target_height)
        self._consumed = False
        self._is_open = True

    def read(self) -> FramePacket | None:
        if not self._is_open:
            raise SourceOpenError("Görüntü kaynağı açılmadan okunamaz.")
        if self._consumed or self._image is None:
            return None

        self._consumed = True
        return FramePacket(
            frame_index=0,
            image=self._image,
            source_type=self.source_type,
            source_name=self.source_name,
            captured_at_utc=datetime.now(UTC),
        )

    def close(self) -> None:
        self._image = None
        self._is_open = False
