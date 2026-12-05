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
