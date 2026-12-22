"""Record the annotated live camera view to MP4 so a drive can be replayed and shown later.

The worker processes frames at a variable rate (network, GPU), but MP4 needs a constant
frame rate. Frames are therefore placed on a wall-clock timeline at `fps`: a fast stream is
thinned and a slow one is held, so one minute of driving plays back as one minute.

The video is split into segments (default 5 minutes). An MP4 is only playable once it is
closed, so if the worker dies mid-drive only the open segment is lost, not the whole drive.
A segment is written as `.partial` and renamed when complete; only complete parts are listed.

A second recorder with kind="raw" can store the unannotated camera frames next to the
annotated video (`session_<id>_raw_partNNN.mp4`). Raw parts are evaluation/training material
for the detectors (boxes and the FPS overlay baked into the annotated video bias both); they are
not listed for playback.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# H.264 plays in browsers; MPEG-4 Part 2 is the fallback when no H.264 encoder is present.
_FOURCCS = ("avc1", "mp4v")
# After a stall longer than this (stream drop, pause) the timeline restarts instead of
# filling the gap with a frozen frame.
MAX_HOLD_S = 2.0
_PART_RE = re.compile(r"^session_(\d+)_part(\d{3})\.mp4$")
_KIND_RE = re.compile(r"^[a-z]{0,16}$")


def _staging_dir(final_dir: Path) -> Path:
    """Where open segments are written. Windows' H.264 encoder (Media Foundation) cannot open
    non-ASCII paths (e.g. "Masaüstü"), so such folders stage in the ASCII temp dir instead."""
    if str(final_dir).isascii():
        return final_dir
    temp = Path(tempfile.gettempdir()) / "roadguard_recordings"
    return temp if str(temp).isascii() else final_dir


def recordings_dir(storage_root: Path | str) -> Path:
    return (Path(storage_root) / "recordings").resolve()


def part_name(session_id: int, part: int, kind: str = "") -> str:
    """File name of a segment; `kind` (e.g. "raw") marks a non-annotated stream."""
    if not _KIND_RE.fullmatch(kind):
        raise ValueError(f"Invalid recording kind: {kind!r}")
    infix = f"{kind}_" if kind else ""
    return f"session_{int(session_id)}_{infix}part{int(part):03d}.mp4"


@dataclass(frozen=True, slots=True)
class RecordingPart:
    name: str
    path: Path
    size_bytes: int


def list_parts(storage_root: Path | str, session_id: int) -> list[RecordingPart]:
    """Completed recording segments of a session, in order."""
    folder = recordings_dir(storage_root)
    if not folder.is_dir():
        return []
    parts: list[tuple[int, RecordingPart]] = []
    for path in folder.glob(f"session_{int(session_id)}_part*.mp4"):
        match = _PART_RE.match(path.name)
        if match is None or int(match.group(1)) != int(session_id):
            continue
        parts.append((int(match.group(2)), RecordingPart(path.name, path, path.stat().st_size)))
    return [p for _, p in sorted(parts)]


def resolve_part(storage_root: Path | str, session_id: int, name: str) -> Path | None:
    """Path of a completed part by file name, or None (also for anything not a valid name)."""
    match = _PART_RE.match(name)
    if match is None or int(match.group(1)) != int(session_id):
        return None
    path = recordings_dir(storage_root) / name
    return path if path.is_file() else None


WriterFactory = Callable[[Path, int, tuple[int, int]], object]


def _open_writer(path: Path, fps: int, size: tuple[int, int]) -> cv2.VideoWriter | None:
    for code in _FOURCCS:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*code), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    return None


class LiveRecorder:
    """Writes frames of one live session (annotated, or raw with kind="raw") into MP4 segments."""

    def __init__(
        self,
        storage_root: Path | str,
        session_id: int,
        *,
        fps: int = 15,
        max_width: int = 1280,
        segment_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        writer_factory: Callable[..., object] = _open_writer,
        kind: str = "",
    ) -> None:
        part_name(session_id, 1, kind)  # validates kind
        self._kind = kind
        self._folder = recordings_dir(storage_root)
        self._session_id = int(session_id)
        self._fps = int(fps)
        self._max_width = int(max_width)
        self._segment_frames = max(1, int(segment_seconds * fps))
        self._clock = clock
        self._writer_factory = writer_factory
        self._writer: object | None = None
        self._size: tuple[int, int] | None = None
        self._part = 0
        self._part_frames = 0
        self._partial: Path | None = None
        self._t0 = 0.0
        self._written = 0  # frames on the current timeline
        self._last_t = 0.0  # 0 = no frame yet
        self._failed = False
        self.frames_written = 0

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        if self._size is None:
            if width > self._max_width:
                scale = self._max_width / width
                width, height = self._max_width, int(round(height * scale))
            # Encoders want even dimensions.
            self._size = (width - width % 2, height - height % 2)
        if (image.shape[1], image.shape[0]) != self._size:
            image = cv2.resize(image, self._size, interpolation=cv2.INTER_AREA)
        return image

    def _start_part(self) -> bool:
        self._folder.mkdir(parents=True, exist_ok=True)
        staging = _staging_dir(self._folder)
        staging.mkdir(parents=True, exist_ok=True)
        self._part += 1
        self._part_frames = 0
        name = part_name(self._session_id, self._part, self._kind)
        self._partial = staging / name.replace(".mp4", ".partial.mp4")
        assert self._size is not None
        self._writer = self._writer_factory(self._partial, self._fps, self._size)
        if self._writer is None:
            logger.warning("Live recording disabled: no MP4 encoder available.")
            self._failed = True
            return False
        return True

    def _finish_part(self) -> None:
        if self._writer is None:
            return
        self._writer.release()  # type: ignore[attr-defined]
        self._writer = None
        partial, self._partial = self._partial, None
        if partial is None or not partial.exists():
            return
        if self._part_frames == 0:
            partial.unlink(missing_ok=True)
            return
        final = self._folder / part_name(self._session_id, self._part, self._kind)
        shutil.move(str(partial), str(final))
        logger.info("Saved live recording %s (%d frames)", final.name, self._part_frames)

    def write(self, image: np.ndarray) -> None:
        """Add the newest frame; never raises (recording must not stop detection)."""
        if self._failed:
            return
        try:
            self._write(image)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live recording stopped: %s", type(exc).__name__)
            self._failed = True
            self.close()

    def _write(self, image: np.ndarray) -> None:
        now = self._clock()
        if self._last_t == 0.0 or now - self._last_t > MAX_HOLD_S:
            # (Re)start the timeline so that this frame takes the first slot.
            self._t0 = now - 1.0 / self._fps
            self._written = 0
        self._last_t = now
        due = int((now - self._t0) * self._fps + 1e-6)  # epsilon: float slot boundaries
        if due <= self._written:
            return  # stream faster than the video rate: drop
        frame = self._prepare(image)
        for _ in range(due - self._written):
            if self._writer is None and not self._start_part():
                return
            self._writer.write(frame)  # type: ignore[union-attr]
            self._part_frames += 1
            self.frames_written += 1
            if self._part_frames >= self._segment_frames:
                self._finish_part()
        self._written = due

    def close(self) -> None:
        try:
            self._finish_part()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not finalize live recording: %s", type(exc).__name__)
