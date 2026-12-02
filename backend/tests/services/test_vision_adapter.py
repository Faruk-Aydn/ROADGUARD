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


def test_adapter_handles_resolved_cuda0_device_across_all_preferences(tmp_path: Path) -> None:
    class _ResolvedCudaDetector(_FakeAdapterDetector):
        @property
        def device(self) -> str:
            return "cuda:0" if self._loaded else "cpu"

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    img_upload = storage.store_upload(
        io.BytesIO(_make_png_bytes()),
        original_filename="cuda_test.png",
        source_type=SourceType.IMAGE,
        user_id=1,
        session_id=301,
    )
    avi_bytes = _write_avi(tmp_path / "cuda_vid.avi", frames=3)
    vid_upload = storage.store_upload(
        io.BytesIO(avi_bytes),
        original_filename="cuda_vid.avi",
        source_type=SourceType.VIDEO,
        user_id=1,
        session_id=302,
    )

    for pref in ("auto", "cuda", "cpu"):
        detector = _ResolvedCudaDetector()
        adapter = VisionAdapter(storage, detector=detector, device=pref, min_track_frames=2)

        img_session = AnalysisSession(
            id=301,
            source_type=SourceType.IMAGE.value,
            source_name="cuda_test.png",
            input_file_path=img_upload.relative_path,
            confidence_threshold=0.35,
            status=SessionStatus.PROCESSING.value,
        )
        res_img = adapter.run_session(img_session)
        assert res_img.device == "cuda:0"
        assert res_img.frames_processed == 1
        assert len(res_img.events) == 1

        vid_session = AnalysisSession(
            id=302,
            source_type=SourceType.VIDEO.value,
            source_name="cuda_vid.avi",
            input_file_path=vid_upload.relative_path,
            confidence_threshold=0.35,
            status=SessionStatus.PROCESSING.value,
        )
        res_vid = adapter.run_session(vid_session)
        assert res_vid.device == "cuda:0"
        assert res_vid.frames_processed == 3
        adapter.close()


@pytest.mark.hardware
def test_adapter_real_yolo_runs_image_on_rtx3050_cuda_and_cpu(tmp_path: Path) -> None:
    import torch

    repo_root = Path(__file__).resolve().parents[3]
    weights_path = repo_root / "models" / "weights" / "rdd2022-yolov8s.pt"
    classes_cfg_path = repo_root / "vision" / "configs" / "model_classes.yaml"
    showcase_path = repo_root / "data" / "samples" / "rdd2022_showcase.jpg"

    assert weights_path.is_file()
    assert classes_cfg_path.is_file()
    assert showcase_path.is_file()

    storage = StorageService(tmp_path / "storage", min_free_disk_bytes=0)
    upload = storage.store_upload(
        io.BytesIO(showcase_path.read_bytes()),
        original_filename="rdd2022_showcase.jpg",
        source_type=SourceType.IMAGE,
        user_id=1,
        session_id=401,
    )
    session = AnalysisSession(
        id=401,
        source_type=SourceType.IMAGE.value,
        source_name="rdd2022_showcase.jpg",
        input_file_path=upload.relative_path,
        confidence_threshold=0.25,
        status=SessionStatus.PROCESSING.value,
    )

    # Real auto -> RTX 3050 cuda:0 when CUDA available
    assert torch.cuda.is_available(), "RTX 3050 CUDA is expected in this environment"
    cuda_adapter = VisionAdapter(
        storage,
        weights_path=weights_path,
        classes_config_path=classes_cfg_path,
        device="auto",
    )
    try:
        cuda_res = cuda_adapter.run_session(session)
        assert cuda_res.device == "cuda:0"
        assert cuda_res.frames_processed == 1
        assert len(cuda_res.events) >= 1
    finally:
        cuda_adapter.close()

    # Real explicit CPU execution
    cpu_adapter = VisionAdapter(
        storage,
        weights_path=weights_path,
        classes_config_path=classes_cfg_path,
        device="cpu",
    )
    try:
        cpu_res = cpu_adapter.run_session(session)
        assert cpu_res.device == "cpu"
        assert cpu_res.frames_processed == 1
        assert len(cpu_res.events) >= 1
    finally:
        cpu_adapter.close()
