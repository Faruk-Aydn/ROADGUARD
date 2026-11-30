"""Unit tests for VisionAdapter bridging AnalysisSession and roadguard_vision."""

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.errors import SourceOpenError
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection

from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.enums import SessionStatus, SourceType
from app.services.storage_service import StorageService
from app.services.vision_adapter import VisionAdapter


class _FakeAdapterDetector(BaseDetector):
    def __init__(self) -> None:
        self._loaded = False
        self.load_calls = 0
        self.close_calls = 0
        self.tracker_resets = 0
        self.confidence_history: list[float] = []
        self._current_conf = 0.35

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def model_names(self) -> dict[int, str]:
        return {0: "longitudinal_crack", 3: "pothole"}

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def set_confidence_threshold(self, confidence_threshold: float) -> None:
        self._current_conf = confidence_threshold
        self.confidence_history.append(confidence_threshold)

    def detect(self, image: np.ndarray) -> list[Detection]:
        return [
            Detection(
                class_id=3,
                raw_class_name="pothole",
                damage_type=DamageType.POTHOLE,
                confidence=0.88,
                bbox=BoundingBox(x=10, y=15, width=40, height=30),
            )
        ]

    def track(self, image: np.ndarray) -> list[TrackedDetection]:
        return [
            TrackedDetection(
                track_id=7,
                detection=Detection(
                    class_id=0,
                    raw_class_name="longitudinal_crack",
                    damage_type=DamageType.CRACK,
                    confidence=0.79,
                    bbox=BoundingBox(x=20, y=25, width=50, height=20),
                ),
            )
        ]

    def reset_tracker(self) -> None:
        self.tracker_resets += 1

    def close(self) -> None:
        self.close_calls += 1
        self._loaded = False


def _make_png_bytes() -> bytes:
    img = np.full((120, 160, 3), 110, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    return encoded.tobytes()


def _write_avi(path: Path, frames: int = 4) -> bytes:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()
    for idx in range(frames):
        writer.write(np.full((120, 160, 3), 40 + idx * 20, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def test_adapter_runs_image_video_and_demo_reusing_single_loaded_model(tmp_path: Path) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    detector = _FakeAdapterDetector()
    adapter = VisionAdapter(storage, detector=detector, min_track_frames=3)

    img_upload = storage.store_upload(
        io.BytesIO(_make_png_bytes()),
        original_filename="yol_çukur.png",
        source_type=SourceType.IMAGE,
        user_id=1,
        session_id=101,
    )
    img_session = AnalysisSession(
        id=101,
        source_type=SourceType.IMAGE.value,
        source_name="yol_çukur.png",
        input_file_path=img_upload.relative_path,
        confidence_threshold=0.35,
        status=SessionStatus.PROCESSING.value,
    )

    img_result = adapter.run_session(img_session)
    assert detector.load_calls == 1
    assert img_result.frames_processed == 1
    assert img_result.total_detections == 1
    assert len(img_result.events) == 1
    assert img_result.events[0].event.track_id is None
    assert img_result.events[0].evidence is not None
    assert img_result.evidence_root is not None
    assert (img_result.evidence_root / img_result.events[0].evidence.annotated_rel_path).is_file()

    # Run VIDEO session -> model must NOT be reloaded, confidence updates cleanly
    avi_bytes = _write_avi(tmp_path / "sample.avi", frames=4)
    vid_upload = storage.store_upload(
        io.BytesIO(avi_bytes),
        original_filename="cadde.avi",
        source_type=SourceType.VIDEO,
        user_id=1,
        session_id=102,
    )
    vid_session = AnalysisSession(
        id=102,
        source_type=SourceType.VIDEO.value,
        source_name="cadde.avi",
        input_file_path=vid_upload.relative_path,
        confidence_threshold=0.55,
        status=SessionStatus.PROCESSING.value,
    )

    vid_result = adapter.run_session(vid_session)
    assert detector.load_calls == 1
    assert detector.confidence_history == [0.35, 0.55]
    assert detector.tracker_resets == 1
    assert vid_result.frames_processed == 4
    assert len(vid_result.events) == 1
    assert vid_result.events[0].event.track_id == 7

    # Run DEMO session
    demo_session = AnalysisSession(
        id=103,
        source_type=SourceType.DEMO.value,
        source_name="demo.avi",
        input_file_path=vid_upload.relative_path,
        confidence_threshold=0.45,
        status=SessionStatus.PROCESSING.value,
    )
    demo_result = adapter.run_session(demo_session)
    assert detector.load_calls == 1
    assert demo_result.source_type == "DEMO"
    assert demo_result.frames_processed == 4

    adapter.close()
    assert detector.close_calls == 1
    assert not adapter.is_loaded


def test_adapter_rejects_missing_or_unsafe_input_paths(tmp_path: Path) -> None:
    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    detector = _FakeAdapterDetector()
    adapter = VisionAdapter(storage, detector=detector)

    no_path_session = AnalysisSession(
        id=201,
        source_type=SourceType.IMAGE.value,
        source_name="missing.png",
        input_file_path=None,
        confidence_threshold=0.35,
        status=SessionStatus.PROCESSING.value,
    )
    with pytest.raises(SourceOpenError):
        adapter.run_session(no_path_session)

    traversal_session = AnalysisSession(
        id=202,
        source_type=SourceType.IMAGE.value,
        source_name="bad.png",
        input_file_path="../outside.png",
        confidence_threshold=0.35,
        status=SessionStatus.PROCESSING.value,
    )
    with pytest.raises(AppError) as exc_info:
        adapter.run_session(traversal_session)
    assert exc_info.value.code == "INVALID_STORAGE_PATH"

    missing_file_session = AnalysisSession(
        id=203,
        source_type=SourceType.IMAGE.value,
        source_name="gone.png",
        input_file_path="uploads/u1/s203/does_not_exist.png",
        confidence_threshold=0.35,
        status=SessionStatus.PROCESSING.value,
    )
    with pytest.raises(SourceOpenError):
        adapter.run_session(missing_file_session)
