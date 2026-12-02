"""End-to-end tests for VisionPipeline orchestration."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.config import PipelineConfig, load_model_classes_config
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector
from roadguard_vision.errors import ModelHashMismatchError, ModelUnavailableError
from roadguard_vision.pipeline.pipeline import VisionPipeline
from roadguard_vision.sources.camera import CameraSource
from roadguard_vision.sources.image import ImageSource
from roadguard_vision.sources.video import VideoFileSource
from roadguard_vision.storage.evidence_writer import EvidenceWriter
from roadguard_vision.tracking.deduplicator import DeduplicatorConfig
from roadguard_vision.types import (
    BoundingBox,
    DamageType,
    Detection,
    FrameResult,
    SourceType,
    TrackedDetection,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
CLASSES_CONFIG_PATH = REPO_ROOT / "vision" / "configs" / "model_classes.yaml"
SHOWCASE_IMAGE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


class _FakeDetector(BaseDetector):
    def __init__(
        self,
        *,
        image_detections: list[Detection] | None = None,
        track_frames: list[list[TrackedDetection]] | None = None,
        raise_on_track: Exception | None = None,
    ) -> None:
        self._loaded = False
        self._image_detections = image_detections or []
        self._track_frames = track_frames or []
        self._track_idx = 0
        self._raise_on_track = raise_on_track
        self.tracker_resets = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def model_names(self) -> dict[int, str] | None:
        return {0: "longitudinal_crack", 3: "pothole"}

    def load(self) -> None:
        self._loaded = True

    def detect(self, image: np.ndarray) -> list[Detection]:
        return list(self._image_detections)

    def track(self, image: np.ndarray) -> list[TrackedDetection]:
        if self._raise_on_track is not None:
            raise self._raise_on_track
        if self._track_idx >= len(self._track_frames):
            return []
        result = self._track_frames[self._track_idx]
        self._track_idx += 1
        return list(result)

    def reset_tracker(self) -> None:
        self.tracker_resets += 1
        self._track_idx = 0

    def close(self) -> None:
        self._loaded = False


def _det(damage_type: DamageType = DamageType.POTHOLE, conf: float = 0.85) -> Detection:
    return Detection(
        class_id=3 if damage_type == DamageType.POTHOLE else 0,
        raw_class_name="pothole" if damage_type == DamageType.POTHOLE else "longitudinal_crack",
        damage_type=damage_type,
        confidence=conf,
        bbox=BoundingBox(x=20, y=30, width=80, height=50),
    )


def _write_test_video(path: Path, frame_count: int = 5) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for idx in range(frame_count):
        frame = np.full((240, 320, 3), 30 + idx * 15, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _write_test_image(path: Path) -> None:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    encoded.tofile(str(path))


def test_pipeline_image_mode_saves_evidence_without_fake_track_ids(tmp_path: Path) -> None:
    img_path = tmp_path / "yol_örnek" / "çukur.png"
    img_path.parent.mkdir(parents=True)
    _write_test_image(img_path)

    evidence_dir = tmp_path / "evidence"
    detector = _FakeDetector(image_detections=[_det(DamageType.POTHOLE, 0.91)])
    pipeline = VisionPipeline(
        detector,
        session_id="img01",
        evidence_writer=EvidenceWriter(evidence_dir),
    )

    summary = pipeline.run(ImageSource(img_path))

    assert summary.source_type == SourceType.IMAGE
    assert summary.total_frames == 1
    assert summary.frames_with_detections == 1
    assert summary.total_detections == 1
    assert summary.deduplication is None
    assert len(summary.emitted_events) == 1

    recorded = summary.emitted_events[0]
    assert recorded.event.track_id is None
    assert recorded.event.event_key == "simg01-f0-d0"
    assert recorded.evidence is not None
    assert (evidence_dir / recorded.evidence.original_rel_path).is_file()
    assert (evidence_dir / recorded.evidence.annotated_rel_path).is_file()
    assert (evidence_dir / recorded.evidence.thumbnail_rel_path).is_file()


def test_pipeline_video_deduplicates_tracks_and_discards_unconfirmed(tmp_path: Path) -> None:
    video_path = tmp_path / "road.avi"
    _write_test_video(video_path, frame_count=5)

    pothole_track = TrackedDetection(track_id=7, detection=_det(DamageType.POTHOLE, 0.88))
    transient_crack = TrackedDetection(track_id=9, detection=_det(DamageType.CRACK, 0.65))
    detector = _FakeDetector(
        track_frames=[
            [pothole_track, transient_crack],
            [pothole_track],
            [pothole_track],
            [pothole_track],
            [pothole_track],
        ]
    )

    evidence_dir = tmp_path / "evidence"
    seen_frames: list[FrameResult] = []
    pipeline = VisionPipeline(
        detector,
        session_id="vid01",
        deduplicator_config=DeduplicatorConfig(min_track_frames=3, max_missing_frames=10),
        evidence_writer=EvidenceWriter(evidence_dir),
    )

    summary = pipeline.run(VideoFileSource(video_path), on_frame=seen_frames.append)

    assert detector.tracker_resets == 1
    assert summary.source_type == SourceType.VIDEO
    assert summary.total_frames == 5
    assert summary.frames_with_detections == 5
    assert summary.total_detections == 6
    assert len(seen_frames) == 5
    assert len(summary.emitted_events) == 1
    assert summary.emitted_events[0].event.track_id == 7
    assert summary.deduplication is not None
    assert summary.deduplication.emitted_event_count == 1
    assert summary.deduplication.discarded_unconfirmed_count == 1


def test_pipeline_empty_detections_and_max_frames_limit(tmp_path: Path) -> None:
    video_path = tmp_path / "empty_road.avi"
    _write_test_video(video_path, frame_count=5)

    detector = _FakeDetector(track_frames=[[], [], [], [], []])
    pipeline = VisionPipeline(detector, session_id="empty01")
    summary = pipeline.run(VideoFileSource(video_path), max_frames=3)

    assert summary.total_frames == 3
    assert summary.frames_with_detections == 0
    assert summary.total_detections == 0
    assert summary.emitted_events == ()
    assert summary.deduplication is not None
    assert summary.deduplication.emitted_event_count == 0


def test_pipeline_handles_keyboard_interrupt_and_closes_source(tmp_path: Path) -> None:
    video_path = tmp_path / "interrupt.avi"
    _write_test_video(video_path, frame_count=5)

    detector = _FakeDetector(track_frames=[[], [], [], [], []])
    pipeline = VisionPipeline(detector, session_id="int01")
    source = VideoFileSource(video_path)

    def _interrupt_after_two(result: FrameResult) -> None:
        if result.packet.frame_index >= 1:
            raise KeyboardInterrupt

    summary = pipeline.run(source, on_frame=_interrupt_after_two)

    assert summary.interrupted is True
    assert summary.total_frames == 2
    assert source.is_open is False


def test_pipeline_camera_cleans_up_on_detector_exception() -> None:
    class _FakeCapture:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def set(self, prop_id: int, value: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeCapture()
    source = CameraSource(device_index=0, capture_factory=lambda _idx: fake_cap)
    detector = _FakeDetector(raise_on_track=RuntimeError("inference boom"))
    pipeline = VisionPipeline(detector, session_id="cam01")

    with pytest.raises(RuntimeError, match="inference boom"):
        pipeline.run(source)

    assert fake_cap.released is True
    assert source.is_open is False


def test_pipeline_propagates_missing_model_and_hash_mismatch(tmp_path: Path) -> None:
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    img_path = tmp_path / "road.png"
    _write_test_image(img_path)

    missing_detector = YoloRoadDamageDetector(
        tmp_path / "missing.pt",
        classes_cfg,
        PipelineConfig(device="cpu"),
    )
    with pytest.raises(ModelUnavailableError):
        VisionPipeline(missing_detector).run(ImageSource(img_path))

    corrupt_weights = tmp_path / "corrupt.pt"
    corrupt_weights.write_bytes(b"corrupt-weights")
    hash_mismatch_detector = YoloRoadDamageDetector(
        corrupt_weights,
        classes_cfg,
        PipelineConfig(device="cpu"),
    )
    with pytest.raises(ModelHashMismatchError):
        VisionPipeline(hash_mismatch_detector).run(ImageSource(img_path))


@pytest.mark.hardware
def test_pipeline_real_yolo_image_and_video_end_to_end(tmp_path: Path) -> None:
    assert REAL_WEIGHTS_PATH.is_file(), f"Missing model weights: {REAL_WEIGHTS_PATH}"
    assert SHOWCASE_IMAGE_PATH.is_file(), f"Missing showcase image: {SHOWCASE_IMAGE_PATH}"

    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    cfg = PipelineConfig(device="auto", confidence_threshold=0.25, min_track_frames=3)
    detector = YoloRoadDamageDetector(REAL_WEIGHTS_PATH, classes_cfg, cfg)

    try:
        image_evidence_dir = tmp_path / "img_evidence"
        img_pipeline = VisionPipeline(
            detector,
            session_id="realimg",
            pipeline_config=cfg,
            evidence_writer=EvidenceWriter(image_evidence_dir),
        )
        img_summary = img_pipeline.run(ImageSource(SHOWCASE_IMAGE_PATH))
        assert img_summary.total_frames == 1
        assert len(img_summary.emitted_events) >= 1
        assert img_summary.metrics.avg_inference_ms > 0
        for rec in img_summary.emitted_events:
            assert rec.event.track_id is None
            assert rec.evidence is not None
            assert (image_evidence_dir / rec.evidence.annotated_rel_path).is_file()

        # Build a short 10-frame video from the real showcase frame to exercise ByteTrack + dedup
        raw_bytes = np.fromfile(str(SHOWCASE_IMAGE_PATH), dtype=np.uint8)
        frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        assert frame is not None
        height, width = frame.shape[:2]

        video_path = tmp_path / "showcase_10f.avi"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (width, height),
        )
        assert writer.isOpened()
        for _ in range(10):
            writer.write(frame)
        writer.release()

        video_evidence_dir = tmp_path / "vid_evidence"
        vid_pipeline = VisionPipeline(
            detector,
            session_id="realvid",
            pipeline_config=cfg,
            deduplicator_config=DeduplicatorConfig(min_track_frames=3, max_missing_frames=10),
            evidence_writer=EvidenceWriter(video_evidence_dir),
        )
        vid_summary = vid_pipeline.run(VideoFileSource(video_path))
        assert vid_summary.total_frames == 10
        assert vid_summary.deduplication is not None
        assert vid_summary.deduplication.emitted_event_count >= 1
        assert len(vid_summary.emitted_events) < vid_summary.total_detections
        for rec in vid_summary.emitted_events:
            assert rec.event.track_id is not None
            assert rec.evidence is not None
            assert (video_evidence_dir / rec.evidence.thumbnail_rel_path).is_file()
    finally:
        detector.close()
