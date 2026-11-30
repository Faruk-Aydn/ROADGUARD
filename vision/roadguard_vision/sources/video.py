"""Sequential video file frame source supporting standard VIDEO and labeled DEMO modes."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.types import FramePacket, SourceType


class VideoFileSource(FrameSource):
    """Reads video frames sequentially without dropping frames."""

    def __init__(
        self,
        path: Path | str,
        *,
        is_demo: bool = False,
        target_width: int | None = None,
        target_height: int | None = None,
        capture_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._path = Path(path)
        self._is_demo = is_demo
        self._target_width = target_width
        self._target_height = target_height
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._capture: Any = None
        self._frame_index = 0

    @property
    def is_open(self) -> bool:
        return self._capture is not None and bool(self._capture.isOpened())

    @property
    def source_type(self) -> SourceType:
        return SourceType.DEMO if self._is_demo else SourceType.VIDEO

    @property
    def source_name(self) -> str:
        return self._path.name

    def open(self) -> None:
        if not self._path.is_file():
            raise SourceOpenError(f"Video dosyası bulunamadı: {self._path}")

        capture = self._capture_factory(str(self._path))
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise SourceOpenError(f"Video dosyası açılamadı: {self._path}")

        self._capture = capture
        self._frame_index = 0

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise SourceOpenError("Video kaynağı açılmadan kare okunamaz.")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            self.close()
            return None

        if self._target_width is not None and self._target_height is not None:
            h, w = frame.shape[:2]
            if w != self._target_width or h != self._target_height:
                frame = cv2.resize(
                    frame,
                    (self._target_width, self._target_height),
                    interpolation=cv2.INTER_AREA,
                )

        pos_ms_raw = self._capture.get(cv2.CAP_PROP_POS_MSEC)
        video_position_ms = int(pos_ms_raw) if pos_ms_raw and pos_ms_raw >= 0 else None

        packet = FramePacket(
            frame_index=self._frame_index,
            image=frame,
            source_type=self.source_type,
            source_name=self.source_name,
            captured_at_utc=datetime.now(UTC),
            video_position_ms=video_position_ms,
        )
        self._frame_index += 1
        return packet

    def close(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
