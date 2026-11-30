"""Tests for YoloRoadDamageDetector, integrity/class checks, CPU/CUDA, and ByteTrack."""

from pathlib import Path

import cv2
import pytest

from roadguard_vision.config import (
    ModelClassMismatchError,
    PipelineConfig,
    load_model_classes_config,
)
from roadguard_vision.detectors import YoloRoadDamageDetector
from roadguard_vision.errors import ModelHashMismatchError, ModelUnavailableError
from roadguard_vision.sources import VideoFileSource
from roadguard_vision.types import DamageType

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSES_CONFIG_PATH = REPO_ROOT / "vision" / "configs" / "model_classes.yaml"
WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
SAMPLE_IMAGE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


class _FakeModelWithBadClasses:
    names = {0: "pothole", 1: "crack"}


def test_missing_weights_raises_model_unavailable(tmp_path: Path) -> None:
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    detector = YoloRoadDamageDetector(
        weights_path=tmp_path / "does_not_exist.pt",
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="cpu"),
    )
    with pytest.raises(ModelUnavailableError):
        detector.load()
    assert detector.is_loaded is False


def test_sha256_mismatch_raises_hash_error(tmp_path: Path) -> None:
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    bad_weights = tmp_path / "fake.pt"
    bad_weights.write_bytes(b"corrupted-weights-content")

    detector = YoloRoadDamageDetector(
        weights_path=bad_weights,
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="cpu"),
    )
    with pytest.raises(ModelHashMismatchError):
        detector.load()
    assert detector.is_loaded is False


def test_class_mismatch_raises_and_leaves_detector_unloaded(tmp_path: Path) -> None:
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH).model_copy(
        update={"weights_sha256": None}
    )
    dummy_weights = tmp_path / "dummy.pt"
    dummy_weights.write_bytes(b"placeholder")

    detector = YoloRoadDamageDetector(
        weights_path=dummy_weights,
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="cpu"),
        model_factory=lambda _path: _FakeModelWithBadClasses(),
    )
    with pytest.raises(ModelClassMismatchError):
        detector.load()
    assert detector.is_loaded is False


def _require_real_assets() -> None:
    if not WEIGHTS_PATH.is_file() or not SAMPLE_IMAGE_PATH.is_file():
        pytest.skip(
            "Real weights or sample image not present; run `python scripts/download_model.py "
            "--include-showcase` first."
        )


def test_cpu_inference_on_real_road_image() -> None:
    _require_real_assets()
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    detector = YoloRoadDamageDetector(
        weights_path=WEIGHTS_PATH,
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="cpu", confidence_threshold=0.25, imgsz=640),
    )
    detector.load()
    try:
        assert detector.is_loaded is True
        assert detector.device == "cpu"
        image = cv2.imread(str(SAMPLE_IMAGE_PATH))
        assert image is not None

        detections = detector.detect(image)
        assert len(detections) > 0
        for det in detections:
            assert det.damage_type in {DamageType.POTHOLE, DamageType.CRACK}
            assert 0.25 <= det.confidence <= 1.0
            assert det.bbox.width > 0 and det.bbox.height > 0
    finally:
        detector.close()
        assert detector.is_loaded is False


def test_cuda_inference_on_real_road_image() -> None:
    _require_real_assets()
    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    detector = YoloRoadDamageDetector(
        weights_path=WEIGHTS_PATH,
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="cuda", confidence_threshold=0.25, imgsz=640),
    )
    detector.load()
    try:
        assert detector.device == "cuda:0"
        image = cv2.imread(str(SAMPLE_IMAGE_PATH))
        assert image is not None

        detections = detector.detect(image)
        assert len(detections) > 0
    finally:
        detector.close()


def test_bytetrack_id_continuity_on_video_sequence(tmp_path: Path) -> None:
    _require_real_assets()
    base_img = cv2.imread(str(SAMPLE_IMAGE_PATH))
    assert base_img is not None
    h, w = base_img.shape[:2]

    # Pan gently across the full height so the real road damage detections remain visible.
    crop_w = max(640, w - 120)
    video_path = tmp_path / "panning_road.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        15.0,
        (960, 540),
    )
    assert writer.isOpened()
    max_dx = max(1, w - crop_w)
    for idx in range(10):
        dx = int((idx / 9) * max_dx)
        crop = base_img[0:h, dx : dx + crop_w]
        resized = cv2.resize(crop, (960, 540))
        writer.write(resized)
    writer.release()

    classes_cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    detector = YoloRoadDamageDetector(
        weights_path=WEIGHTS_PATH,
        classes_config=classes_cfg,
        pipeline_config=PipelineConfig(device="auto", confidence_threshold=0.25, imgsz=640),
    )
    detector.load()
    track_hits: dict[int, int] = {}
    try:
        with VideoFileSource(video_path) as src:
            while (packet := src.read()) is not None:
                tracked = detector.track(packet.image)
                for item in tracked:
                    track_hits[item.track_id] = track_hits.get(item.track_id, 0) + 1

        assert len(track_hits) > 0, "Expected ByteTrack to confirm at least one track ID."
        assert max(track_hits.values()) >= 3, (
            f"Expected at least one track_id to persist across >=3 frames, got {track_hits}"
        )
        detector.reset_tracker()
    finally:
        detector.close()
