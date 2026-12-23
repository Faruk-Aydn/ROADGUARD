"""Sequential video file frame source supporting standard VIDEO and labeled DEMO modes.

With `realtime=True` the file is played back at its recorded speed, like a live camera:
frames are handed out when they are due, frames the pipeline is too slow for are dropped
(a live stream only ever offers its newest frame), and a pause or stall continues where it
stopped instead of skipping the paused part of the video.
"""

import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.types import FramePacket, SourceType

# A gap this long between two reads means the run was paused or stalled, not slow.
_STALL_RESET_S = 1.0
_DEFAULT_FPS = 30.0
# Timestamps come from the uploaded file, so playback must not trust them blindly: a frame
# is never waited for longer than this, and one read never skips more frames than this.
_MAX_TIMESTAMP_GAP_MS = 1000.0
_MAX_DROPS_PER_READ = 300


class VideoFileSource(FrameSource):
    """Reads video frames sequentially (all frames, or paced in real time)."""

    def __init__(
        self,
        path: Path | str,
        *,
        is_demo: bool = False,
        realtime: bool = False,
        target_width: int | None = None,
        target_height: int | None = None,
        capture_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._path = Path(path)
        self._is_demo = is_demo
        self._realtime = realtime
        self._target_width = target_width
        self._target_height = target_height
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._capture: Any = None
        self._frame_index = 0
        self._grabbed = 0
        self._frame_ms = 1000.0 / _DEFAULT_FPS
        self._t0: float | None = None
        self._last_read_end: float | None = None
        self._last_position_ms: float | None = None
        self._dropped = 0

    @property
    def realtime(self) -> bool:
        return self._realtime

    @property
    def dropped_frames(self) -> int:
        """Frames skipped in real-time playback because processing fell behind."""
        return self._dropped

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
        self._grabbed = 0
        self._t0 = None
        self._last_read_end = None
        self._last_position_ms = None
        self._dropped = 0
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self._frame_ms = 1000.0 / fps if 1.0 <= fps <= 240.0 else 1000.0 / _DEFAULT_FPS

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise SourceOpenError("Video kaynağı açılmadan kare okunamaz.")

        if self._realtime:
            frame, video_position_ms = self._read_paced()
        else:
            ok, frame = self._capture.read()
            if not ok:
                frame = None
            video_position_ms = self._position_ms() if frame is not None else None
        if frame is None:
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

    def _position_ms(self) -> int | None:
        pos_ms_raw = self._capture.get(cv2.CAP_PROP_POS_MSEC)
        if not pos_ms_raw or not math.isfinite(pos_ms_raw) or pos_ms_raw < 0:
            return None
        return int(pos_ms_raw)

    def _read_paced(self) -> tuple[Any, int | None]:
        now = self._clock()
        if self._t0 is None:
            self._t0 = now
        elif self._last_read_end is not None and now - self._last_read_end > _STALL_RESET_S:
            self._t0 += now - self._last_read_end  # resume after a pause, do not skip it

        position_ms = 0.0
        drops = 0
        while True:
            if not self._capture.grab():
                return None, None
            self._grabbed += 1
            raw = self._position_ms()
            # Some containers report no timestamps: fall back to the frame count.
            position_ms = float(raw) if raw else (self._grabbed - 1) * self._frame_ms
            self._rebase_on_bad_timestamp(now, position_ms)
            self._last_position_ms = position_ms
            elapsed_ms = (now - self._t0) * 1000.0
            if position_ms >= elapsed_ms - self._frame_ms:
                break
            if drops >= _MAX_DROPS_PER_READ:
                self._t0 = now - position_ms / 1000.0  # give up catching up, go on from here
                break
            drops += 1
            self._dropped += 1  # too late: a live stream would not offer this frame anymore

        ok, frame = self._capture.retrieve()
        if not ok or frame is None:
            return None, None
        wait_s = self._t0 + position_ms / 1000.0 - self._clock()
        if wait_s > 0:
            self._sleep(wait_s)
        self._last_read_end = self._clock()
        return frame, int(position_ms)

    def _rebase_on_bad_timestamp(self, now: float, position_ms: float) -> None:
        """Shift the clock when a timestamp jumps, repeats or runs backwards.

        The frame becomes due one frame interval after the previous one. Its own position is
        still reported unchanged, because the GPS track is matched against it.
        """
        assert self._t0 is not None
        previous = self._last_position_ms
        if previous is None:
            self._t0 = now - position_ms / 1000.0  # the first frame is due immediately
        elif not 0 < position_ms - previous <= _MAX_TIMESTAMP_GAP_MS:
            self._t0 += (previous + self._frame_ms - position_ms) / 1000.0

    def close(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
