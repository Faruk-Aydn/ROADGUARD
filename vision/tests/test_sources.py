"""Tests for ImageSource, VideoFileSource (VIDEO/DEMO), and CameraSource."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.errors import SourceOpenError
from roadguard_vision.sources import CameraSource, ImageSource, VideoFileSource
from roadguard_vision.types import SourceType


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray], *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_image_source_reads_once_then_eof_and_validates_errors(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    sample = np.full((120, 160, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), sample)

    with ImageSource(img_path, target_width=320, target_height=240) as src:
        assert src.is_open is True
        packet = src.read()
        assert packet is not None
        assert packet.source_type == SourceType.IMAGE
        assert packet.source_name == "sample.png"
        assert packet.image.shape == (240, 320, 3)
        assert src.read() is None

    assert src.is_open is False

    with pytest.raises(SourceOpenError):
        with ImageSource(tmp_path / "missing.png"):
            pass

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-image")
    with pytest.raises(SourceOpenError):
        with ImageSource(corrupt):
            pass

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(SourceOpenError):
        with ImageSource(empty_file):
            pass


def test_image_source_supports_turkish_unicode_paths(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "yol_hasarı_örnek"
    unicode_dir.mkdir(parents=True)
    unicode_img_path = unicode_dir / "çukur_görüntü.png"

    sample = np.full((90, 140, 3), 77, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", sample)
    assert ok
    encoded.tofile(str(unicode_img_path))

    with ImageSource(unicode_img_path) as src:
        packet = src.read()
        assert packet is not None
        assert packet.image.shape == (90, 140, 3)
        assert packet.source_type == SourceType.IMAGE
        assert packet.source_name == "çukur_görüntü.png"
        assert src.read() is None

    # ASCII path + resizing still works identically
    ascii_path = tmp_path / "ascii_sample.png"
    ok2, encoded2 = cv2.imencode(".png", sample)
    assert ok2
    encoded2.tofile(str(ascii_path))
    with ImageSource(ascii_path, target_width=70, target_height=45) as resized_src:
        resized_pkt = resized_src.read()
        assert resized_pkt is not None
        assert resized_pkt.image.shape == (45, 70, 3)


def test_video_source_reads_sequential_frames_and_closes_on_eof(tmp_path: Path) -> None:
    video_path = tmp_path / "road_test.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for idx in range(5):
        frame = np.full((240, 320, 3), idx * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with VideoFileSource(video_path) as src:
        packets = []
        while (pkt := src.read()) is not None:
            packets.append(pkt)
        assert len(packets) == 5
        assert [p.frame_index for p in packets] == [0, 1, 2, 3, 4]
        assert all(p.source_type == SourceType.VIDEO for p in packets)
        assert src.is_open is False

    with VideoFileSource(video_path, is_demo=True) as demo_src:
        first = demo_src.read()
        assert first is not None
        assert first.source_type == SourceType.DEMO

    with pytest.raises(SourceOpenError):
        with VideoFileSource(tmp_path / "missing.mp4"):
            pass


def test_camera_source_releases_handle_on_exception_and_rejects_closed() -> None:
    fake_frames = [np.zeros((240, 320, 3), dtype=np.uint8)]
    created_captures: list[_FakeCapture] = []

    def _factory(_idx: int) -> _FakeCapture:
        cap = _FakeCapture(fake_frames, opened=True)
        created_captures.append(cap)
        return cap

    with pytest.raises(RuntimeError, match="boom"):
        with CameraSource(0, target_width=640, target_height=480, capture_factory=_factory) as cam:
            pkt = cam.read()
            assert pkt is not None
            assert pkt.source_type == SourceType.CAMERA
            assert pkt.image.shape == (480, 640, 3)
            raise RuntimeError("boom")

    assert created_captures[0].released is True

    with pytest.raises(SourceOpenError):
        with CameraSource(0, capture_factory=lambda _i: _FakeCapture([], opened=False)):
            pass


def test_image_source_demo_flag_labels_packets(tmp_path: Path) -> None:
    img_path = tmp_path / "demo.png"
    assert cv2.imwrite(str(img_path), np.full((40, 60, 3), 90, dtype=np.uint8))
    with ImageSource(img_path, is_demo=True) as src:
        packet = src.read()
        assert src.source_type == SourceType.DEMO
        assert packet is not None and packet.source_type == SourceType.DEMO


class _TimedCapture:
    """Fake capture with grab/retrieve and per-frame timestamps at a fixed fps."""

    def __init__(self, n_frames: int, fps: float) -> None:
        self._n = n_frames
        self._fps = fps
        self._cur = -1
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return max(self._cur, 0) * 1000.0 / self._fps
        return 0.0

    def grab(self) -> bool:
        if self._cur + 1 >= self._n:
            return False
        self._cur += 1
        return True

    def retrieve(self) -> tuple[bool, np.ndarray]:
        return True, np.full((4, 4, 3), self._cur % 256, dtype=np.uint8)

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.retrieve() if self.grab() else (False, None)

    def release(self) -> None:
        self.released = True


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += seconds


def _realtime_source(tmp_path: Path, cap: _TimedCapture, clock: _Clock) -> VideoFileSource:
    video_path = tmp_path / "walk.mp4"
    video_path.write_bytes(b"x")
    return VideoFileSource(
        video_path, realtime=True, capture_factory=lambda _p: cap, clock=clock, sleep=clock.sleep
    )


def test_realtime_video_waits_for_each_frame_when_processing_is_fast(tmp_path: Path) -> None:
    clock = _Clock()
    src = _realtime_source(tmp_path, _TimedCapture(5, fps=10.0), clock)
    with src:
        positions = []
        while (packet := src.read()) is not None:
            positions.append(packet.video_position_ms)
    assert positions == [0, 100, 200, 300, 400]
    assert clock.slept == pytest.approx(0.4)
    assert src.dropped_frames == 0


def test_realtime_video_drops_late_frames_like_a_live_stream(tmp_path: Path) -> None:
    clock = _Clock()
    src = _realtime_source(tmp_path, _TimedCapture(5, fps=10.0), clock)
    with src:
        positions, indices = [], []
        while (packet := src.read()) is not None:
            positions.append(packet.video_position_ms)
            indices.append(packet.frame_index)
            clock.now += 0.25  # the pipeline needs 250 ms per frame
    assert positions == [0, 200, 400]
    assert indices == [0, 1, 2]  # consecutive, as from a live stream
    assert src.dropped_frames == 2


def test_realtime_video_resumes_after_a_pause_without_skipping(tmp_path: Path) -> None:
    clock = _Clock()
    src = _realtime_source(tmp_path, _TimedCapture(3, fps=10.0), clock)
    with src:
        first = src.read()
        clock.now += 5.0  # paused for 5 s
        second = src.read()
    assert first is not None and second is not None
    assert second.video_position_ms == 100
    assert src.dropped_frames == 0
    assert clock.slept == pytest.approx(0.1)


def test_video_source_is_not_paced_by_default(tmp_path: Path) -> None:
    clock = _Clock()
    video_path = tmp_path / "file.mp4"
    video_path.write_bytes(b"x")
    cap = _TimedCapture(4, fps=10.0)
    src = VideoFileSource(
        video_path, capture_factory=lambda _p: cap, clock=clock, sleep=clock.sleep
    )
    with src:
        count = 0
        while src.read() is not None:
            count += 1
            clock.now += 1.0
    assert count == 4
    assert clock.slept == 0.0


class _StampedCapture(_TimedCapture):
    """Capture whose per-frame timestamps are given explicitly (e.g. a crafted file)."""

    def __init__(self, stamps_ms: list[float], fps: float = 10.0) -> None:
        super().__init__(len(stamps_ms), fps)
        self._stamps = stamps_ms

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._stamps[max(self._cur, 0)]
        return super().get(prop)


@pytest.mark.parametrize(
    "stamps",
    [
        [0.0, 100.0, 9e9, 9e9 + 100, 9e9 + 200],  # huge forward jump
        [0.0, 100.0, 50.0, 60.0, 70.0],  # runs backwards
        [500.0] * 5,  # never advances
        [0.0, 100.0, float("inf"), float("nan"), 400.0],
        [9e9, 9e9 + 100, 9e9 + 200, 9e9 + 300, 9e9 + 400],  # starts far from zero
    ],
)
def test_realtime_video_never_trusts_file_timestamps_for_waiting(
    tmp_path: Path, stamps: list[float]
) -> None:
    clock = _Clock()
    src = _realtime_source(tmp_path, _StampedCapture(stamps), clock)
    frames = 0
    with src:
        while True:
            before = clock.slept
            if src.read() is None:
                break
            frames += 1
            assert clock.slept - before <= 1.0
    assert frames == 5
    assert src.dropped_frames == 0
    assert clock.slept <= 0.5


def test_realtime_video_bounds_frames_dropped_in_one_read(tmp_path: Path) -> None:
    clock = _Clock()
    stamps = [float(i) for i in range(1, 2001)]  # 1 ms apart although the file claims 10 fps
    src = _realtime_source(tmp_path, _StampedCapture(stamps), clock)
    with src:
        assert src.read() is not None
        clock.now += 0.9
        assert src.read() is not None
    assert src.dropped_frames == 300
