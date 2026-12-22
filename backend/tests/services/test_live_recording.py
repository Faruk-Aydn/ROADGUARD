"""Live drive recording: wall-clock pacing, segmenting, safe file lookup, real MP4 output."""

from pathlib import Path

import cv2
import numpy as np

from app.services.live_recording import (
    LiveRecorder,
    list_parts,
    part_name,
    recordings_dir,
    resolve_part,
)


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class _FakeWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.frames = 0
        path.write_bytes(b"")

    def write(self, frame: np.ndarray) -> None:
        self.frames += 1

    def release(self) -> None:
        self.path.write_bytes(b"x" * self.frames)


def _recorder(tmp_path: Path, clock: _Clock, **kwargs) -> tuple[LiveRecorder, list]:
    writers: list[_FakeWriter] = []

    def factory(path: Path, fps: int, size: tuple[int, int]) -> _FakeWriter:
        writer = _FakeWriter(path)
        writers.append(writer)
        return writer

    return LiveRecorder(tmp_path, 7, clock=clock, writer_factory=factory, **kwargs), writers


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_paces_frames_on_wall_clock(tmp_path: Path) -> None:
    clock = _Clock()
    rec, _ = _recorder(tmp_path, clock, fps=10)
    # 30 FPS input for 1 s -> 10 video frames.
    for _ in range(30):
        rec.write(FRAME)
        clock.t += 1 / 30
    assert 10 <= rec.frames_written <= 11
    # 2 FPS input for 1 s -> frames are held so playback still lasts ~1 s.
    before = rec.frames_written
    for _ in range(2):
        clock.t += 0.5
        rec.write(FRAME)
    assert 9 <= rec.frames_written - before <= 11


def test_long_stall_restarts_timeline_instead_of_freezing(tmp_path: Path) -> None:
    clock = _Clock()
    rec, _ = _recorder(tmp_path, clock, fps=10)
    rec.write(FRAME)
    clock.t += 60  # stream dropped for a minute
    rec.write(FRAME)
    assert rec.frames_written == 2


def test_segments_are_finalized_and_listed_in_order(tmp_path: Path) -> None:
    clock = _Clock()
    rec, writers = _recorder(tmp_path, clock, fps=10, segment_seconds=1.0)
    for _ in range(25):
        rec.write(FRAME)
        clock.t += 0.1
    # Two full parts are complete; the third is still being written.
    assert [p.name for p in list_parts(tmp_path, 7)] == [part_name(7, 1), part_name(7, 2)]
    rec.close()
    parts = list_parts(tmp_path, 7)
    assert [p.name for p in parts] == [part_name(7, i) for i in (1, 2, 3)]
    assert [p.size_bytes for p in parts] == [10, 10, 5]
    assert not list(recordings_dir(tmp_path).glob("*.partial.mp4"))
    assert list_parts(tmp_path, 8) == []


def test_resolve_part_rejects_foreign_and_malformed_names(tmp_path: Path) -> None:
    folder = recordings_dir(tmp_path)
    folder.mkdir(parents=True)
    (folder / part_name(7, 1)).write_bytes(b"v")
    assert resolve_part(tmp_path, 7, part_name(7, 1)) == folder / part_name(7, 1)
    assert resolve_part(tmp_path, 8, part_name(7, 1)) is None
    assert resolve_part(tmp_path, 7, "../session_7_part001.mp4") is None
    assert resolve_part(tmp_path, 7, "session_7_part001.partial.mp4") is None
    assert resolve_part(tmp_path, 7, part_name(7, 2)) is None


def test_no_encoder_disables_recording_without_raising(tmp_path: Path) -> None:
    rec = LiveRecorder(tmp_path, 7, writer_factory=lambda *a: None)
    rec.write(FRAME)
    rec.write(FRAME)
    rec.close()
    assert list_parts(tmp_path, 7) == []


def test_real_encoder_writes_playable_mp4(tmp_path: Path) -> None:
    clock = _Clock()
    rec = LiveRecorder(tmp_path, 3, fps=10, max_width=640, clock=clock)
    for i in range(20):
        rec.write(np.full((720, 1280, 3), i * 10, np.uint8))
        clock.t += 0.1
    rec.close()
    parts = list_parts(tmp_path, 3)
    assert len(parts) == 1
    cap = cv2.VideoCapture(str(parts[0].path))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[1] == 640 and frame.shape[0] == 360


def test_non_ascii_storage_stages_in_ascii_temp_and_moves_on_finish(tmp_path: Path) -> None:
    storage = tmp_path / "Masaüstü"
    clock = _Clock()
    staged: list[Path] = []

    def factory(path: Path, fps: int, size: tuple[int, int]) -> _FakeWriter:
        staged.append(path)
        return _FakeWriter(path)

    rec = LiveRecorder(storage, 4, fps=10, clock=clock, writer_factory=factory)
    for _ in range(5):
        rec.write(FRAME)
        clock.t += 0.1
    rec.close()
    assert str(staged[0]).isascii()
    assert not staged[0].exists()
    assert [p.name for p in list_parts(storage, 4)] == [part_name(4, 1)]


def test_raw_kind_writes_separate_parts_that_are_not_listed(tmp_path: Path) -> None:
    clock = _Clock()
    rec, _ = _recorder(tmp_path, clock, fps=10, kind="raw")
    for _ in range(5):
        rec.write(FRAME)
        clock.t += 0.1
    rec.close()
    folder = recordings_dir(tmp_path)
    assert (folder / "session_7_raw_part001.mp4").is_file()
    assert part_name(7, 1, "raw") == "session_7_raw_part001.mp4"
    assert list_parts(tmp_path, 7) == []  # playback lists annotated parts only
    assert resolve_part(tmp_path, 7, "session_7_raw_part001.mp4") is None


def test_invalid_kind_is_rejected(tmp_path: Path) -> None:
    for bad in ("../x", "Raw", "a" * 17):
        try:
            LiveRecorder(tmp_path, 7, kind=bad)
        except ValueError:
            continue
        raise AssertionError(f"kind {bad!r} was accepted")
