"""Network stream source: latest-frame semantics, reconnect, clean end."""

import threading
import time

import numpy as np
import pytest

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources.stream import StreamSource
from roadguard_vision.types import SourceType


class _FakeCapture:
    """Produces numbered frames; `fail_after` frames then reports read failures."""

    def __init__(self, start: int = 0, fail_after: int | None = None, delay: float = 0.0):
        self.n, self.fail_after, self.delay = start, fail_after, delay
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API
        return True

    def set(self, *_: object) -> bool:
        return True

    def read(self):
        time.sleep(self.delay)
        if self.fail_after is not None and self.fail_after <= 0:
            return False, None
        if self.fail_after is not None:
            self.fail_after -= 1
        self.n += 1
        frame = np.full((4, 4, 3), self.n % 256, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True


def _source(factory, **kw) -> StreamSource:
    return StreamSource(
        "http://192.168.43.1:8080/video",
        target_width=None,
        target_height=None,
        capture_factory=factory,
        **kw,
    )


def test_read_returns_latest_frame_and_drops_stale_ones() -> None:
    cap = _FakeCapture(delay=0.002)
    src = _source(lambda _u: cap)
    src.open()
    try:
        time.sleep(0.15)  # producer runs ahead of the consumer
        first = src.read()
        assert first is not None and first.source_type is SourceType.CAMERA
        assert src.dropped_frames > 5  # stale frames were skipped, not queued
        second = src.read()
        assert second is not None and second.frame_index == first.frame_index + 1
        assert int(second.image[0, 0, 0]) != int(first.image[0, 0, 0])
        assert src.source_name == "stream:http://192.168.43.1:8080/video"
    finally:
        src.close()
    assert cap.released


def test_reconnects_after_dropout() -> None:
    caps = [_FakeCapture(fail_after=3, delay=0.001), _FakeCapture(start=100, delay=0.001)]
    lock = threading.Lock()

    def factory(_u: str):
        with lock:
            return caps.pop(0) if caps else None

    src = _source(factory, reconnect_timeout_s=5.0)
    src.open()
    try:
        deadline = time.monotonic() + 5
        value = 0
        while time.monotonic() < deadline and value <= 100:
            packet = src.read()
            assert packet is not None
            value = int(packet.image[0, 0, 0])
        assert value > 100 and src.reconnects == 1
    finally:
        src.close()


def test_ends_when_stream_never_returns() -> None:
    first = [_FakeCapture(fail_after=1)]
    src = _source(
        lambda _u: first.pop() if first else None,
        reconnect_timeout_s=0.3,
        frame_wait_s=0.1,
    )
    src.open()
    assert src.read() is not None
    assert src.read() is None
    src.close()


def test_open_fails_when_unreachable() -> None:
    src = _source(lambda _u: None, open_timeout_s=0.1)
    with pytest.raises(SourceOpenError, match="bağlanılamadı"):
        src.open()
