"""Network camera stream (phone IP camera app: MJPEG over HTTP or RTSP) for in-vehicle use.

Why a reader thread: OpenCV buffers network frames. If inference is even slightly slower than
the stream, latency grows without bound (the "live" view drifts seconds behind the road).
The thread keeps only the newest frame, so the pipeline always sees the present; frames it
could not keep up with are dropped instead of queued. Short drop-outs (Wi-Fi/hotspot hiccups
while driving) are bridged by reconnecting; the source ends only after `reconnect_timeout_s`
without any frame.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import cv2

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.types import FramePacket, SourceType


def _open_ffmpeg(url: str) -> Any:
    # RTSP over TCP: UDP loses packets on mobile networks / VPN relays (smeared frames).
    if url.lower().startswith("rtsp://"):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG)


class StreamSource(FrameSource):
    """Reads the latest frame of a network video stream (http(s)/rtsp URL)."""

    def __init__(
        self,
        url: str,
        *,
        target_width: int | None = 1280,
        target_height: int | None = 720,
        capture_factory: Callable[[str], Any] | None = None,
        open_timeout_s: float = 10.0,
        reconnect_timeout_s: float = 15.0,
        frame_wait_s: float = 2.0,
    ) -> None:
        if not url or "://" not in url:
            raise ValueError("Geçersiz akış adresi.")
        self._url = url
        self._target_width = target_width
        self._target_height = target_height
        self._capture_factory = capture_factory or _open_ffmpeg
        self._open_timeout_s = open_timeout_s
        self._reconnect_timeout_s = reconnect_timeout_s
        self._frame_wait_s = frame_wait_s

        self._lock = threading.Condition()
        self._latest: Any = None
        self._latest_seq = 0
        self._consumed_seq = 0
        self._last_frame_at = 0.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._frame_index = 0
        self.dropped_frames = 0
        self.reconnects = 0

    @property
    def is_open(self) -> bool:
        return self._running

    @property
    def source_type(self) -> SourceType:
        return SourceType.CAMERA

    @property
    def source_name(self) -> str:
        return f"stream:{self._url}"

    def _connect(self) -> Any:
        capture = self._capture_factory(self._url)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            return None
        try:  # keep OpenCV's own queue minimal where the backend supports it
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001 - optional capability
            pass
        return capture

    def open(self) -> None:
        deadline = time.monotonic() + self._open_timeout_s
        capture = self._connect()
        while capture is None and time.monotonic() < deadline:
            time.sleep(0.5)
            capture = self._connect()
        if capture is None:
            raise SourceOpenError(
                "Telefon kamerası akışına bağlanılamadı. Telefon ve bilgisayar aynı ağda mı, "
                "IP kamera uygulamasında sunucu başlatıldı mı?"
            )
        self._running = True
        self._last_frame_at = time.monotonic()
        self._frame_index = 0
        self._thread = threading.Thread(
            target=self._reader, args=(capture,), name="roadguard-stream-reader", daemon=True
        )
        self._thread.start()

    def _reader(self, capture: Any) -> None:
        while self._running:
            ok, frame = (False, None) if capture is None else capture.read()
            if ok and frame is not None:
                with self._lock:
                    if self._latest_seq > self._consumed_seq:
                        self.dropped_frames += 1
                    self._latest = frame
                    self._latest_seq += 1
                    self._last_frame_at = time.monotonic()
                    self._lock.notify_all()
                continue
            # Drop-out: reconnect until the stream returns or the grace period ends.
            if capture is not None:
                capture.release()
                capture = None
            if time.monotonic() - self._last_frame_at > self._reconnect_timeout_s:
                break
            time.sleep(0.5)
            capture = self._connect()
            if capture is not None:
                self.reconnects += 1
        if capture is not None:
            capture.release()
        with self._lock:
            self._running = False
            self._lock.notify_all()

    def read(self) -> FramePacket | None:
        if self._thread is None:
            raise SourceOpenError("Akış kaynağı açılmadan kare okunamaz.")
        with self._lock:
            while self._latest_seq == self._consumed_seq:
                if not self._running:
                    return None
                # Wake periodically so callers can honour stop/pause requests.
                if not self._lock.wait(timeout=self._frame_wait_s):
                    if not self._running:
                        return None
            frame = self._latest
            self._consumed_seq = self._latest_seq

        if self._target_width is not None and self._target_height is not None:
            h, w = frame.shape[:2]
            if w != self._target_width or h != self._target_height:
                frame = cv2.resize(
                    frame, (self._target_width, self._target_height), interpolation=cv2.INTER_AREA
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
        with self._lock:
            self._running = False
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
