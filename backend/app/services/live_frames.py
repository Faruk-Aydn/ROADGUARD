"""File-backed hand-off of the latest processed frame from the vision worker to the API.

The worker and API run as separate processes on the same host and already share
STORAGE_ROOT, so the newest annotated JPEG and its metrics are written atomically to
`<storage>/live/s<id>/` and the API streams them as MJPEG. Only the latest frame is kept.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

_FRAME_NAME = "frame.jpg"
_META_NAME = "meta.json"
_REPLACE_RETRIES = 5


class LiveFrameStore:
    """Atomic latest-frame store keyed by analysis session id."""

    def __init__(self, storage_root: Path | str) -> None:
        self._root = (Path(storage_root) / "live").resolve()

    def session_dir(self, session_id: int) -> Path:
        if session_id <= 0:
            raise ValueError("session_id must be positive")
        return self._root / f"s{int(session_id)}"

    @staticmethod
    def _atomic_write(target: Path, data: bytes) -> None:
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        for attempt in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                # Windows: a reader may hold the target open for a few milliseconds.
                time.sleep(0.01 * (attempt + 1))
        tmp.unlink(missing_ok=True)

    def publish(self, session_id: int, jpeg_bytes: bytes, meta: dict[str, Any]) -> None:
        folder = self.session_dir(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        self._atomic_write(folder / _FRAME_NAME, jpeg_bytes)
        self._atomic_write(
            folder / _META_NAME, json.dumps(meta, ensure_ascii=False, default=str).encode("utf-8")
        )

    def publish_meta(self, session_id: int, meta: dict[str, Any]) -> None:
        folder = self.session_dir(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        self._atomic_write(
            folder / _META_NAME, json.dumps(meta, ensure_ascii=False, default=str).encode("utf-8")
        )

    def read_frame(self, session_id: int) -> tuple[int, bytes] | None:
        """Return (mtime_ns, jpeg bytes) of the newest frame, or None if unavailable."""
        path = self.session_dir(session_id) / _FRAME_NAME
        try:
            mtime = path.stat().st_mtime_ns
            return mtime, path.read_bytes()
        except (FileNotFoundError, PermissionError):
            return None

    def read_meta(self, session_id: int) -> dict[str, Any] | None:
        path = self.session_dir(session_id) / _META_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            return None

    def clear(self, session_id: int) -> None:
        shutil.rmtree(self.session_dir(session_id), ignore_errors=True)
