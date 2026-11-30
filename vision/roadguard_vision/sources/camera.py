"""Live camera frame source wrapping OpenCV VideoCapture with safe cleanup."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import cv2

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.types import FramePacket, SourceType


class CameraSource(FrameSource):
    """Reads live frames from a local camera device index."""

    def __init__(
        self,
        device_index: int = 0,
        *,
        target_width: int | None = 1280,
        target_height: int | None = 720,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        if device_index < 0:
            raise ValueError("device_index must be >= 0")
        self._device_index = device_index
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
        return SourceType.CAMERA

    @property
    def source_name(self) -> str:
        return f"camera:{self._device_index}"

    def open(self) -> None:
        capture = self._capture_factory(self._device_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise SourceOpenError(f"Kamera açılamadı (indeks={self._device_index}).")

        if self._target_width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_width)
        if self._target_height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_height)

        self._capture = capture
        self._frame_index = 0

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise SourceOpenError("Kamera kaynağı açılmadan kare okunamaz.")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None

        if self._target_width is not None and self._target_height is not None:
            h, w = frame.shape[:2]
            if w != self._target_width or h != self._target_height:
                frame = cv2.resize(
                    frame,
                    (self._target_width, self._target_height),
                    interpolation=cv2.INTER_AREA,
                )

        packet = FramePacket(
            frame_index=self._frame_index,
            image=frame,
            source_type=SourceType.CAMERA,
            source_name=self.source_name,
            captured_at_utc=datetime.now(UTC),
        )
        self._frame_index += 1
        return packet

    def close(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
