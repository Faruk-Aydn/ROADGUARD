"""Tests for non-mutating FrameAnnotator on synthetic and real road images."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.config import PipelineConfig, load_model_classes_config
from roadguard_vision.detectors import YoloRoadDamageDetector
from roadguard_vision.pipeline import FrameAnnotator
from roadguard_vision.types import (
    BoundingBox,
    DamageType,
    Detection,
    FrameMetrics,
    TrackedDetection,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSES_CONFIG_PATH = REPO_ROOT / "vision" / "configs" / "model_classes.yaml"
WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
SAMPLE_IMAGE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


def test_annotator_does_not_mutate_source_and_clamps_out_of_bounds_boxes() -> None:
    source = np.zeros((240, 320, 3), dtype=np.uint8)
    original_copy = source.copy()

    tracked = TrackedDetection(
        track_id=3,
        detection=Detection(
            class_id=3,
            raw_class_name="pothole",
            damage_type=DamageType.POTHOLE,
            confidence=0.88,
            bbox=BoundingBox(x=-20, y=-10, width=140, height=90),
        ),
    )
    untracked = Detection(
        class_id=0,
        raw_class_name="longitudinal_crack",
        damage_type=DamageType.CRACK,
        confidence=0.61,
        bbox=BoundingBox(x=250, y=180, width=200, height=150),
    )
    offscreen = Detection(
        class_id=0,
        raw_class_name="longitudinal_crack",
        damage_type=DamageType.CRACK,
        confidence=0.5,
        bbox=BoundingBox(x=500, y=500, width=50, height=50),
    )
    metrics = FrameMetrics(frame_index=0, inference_ms=12.4, total_ms=20.0, fps=50.0)

    annotator = FrameAnnotator()
    annotated = annotator.annotate(source, [tracked, untracked, offscreen], metrics=metrics)

    assert np.array_equal(source, original_copy)
    assert annotated.shape == source.shape
    assert not np.array_equal(annotated, source)

    with pytest.raises(ValueError, match="empty"):
        annotator.annotate(np.array([], dtype=np.uint8), [])


def test_annotator_renders_real_model_detections_on_real_image() -> None:
    if not WEIGHTS_PATH.is_file() or not SAMPLE_IMAGE_PATH.is_file():
        pytest.skip("Real weights or sample image not present.")

    raw_bytes = np.fromfile(str(SAMPLE_IMAGE_PATH), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    assert image is not None
    snapshot = image.copy()

    cfg = load_model_classes_config(CLASSES_CONFIG_PATH)
    detector = YoloRoadDamageDetector(
        weights_path=WEIGHTS_PATH,
        classes_config=cfg,
        pipeline_config=PipelineConfig(device="auto", confidence_threshold=0.25),
    )
    detector.load()
    try:
        detections = detector.detect(image)
        assert len(detections) > 0

        annotator = FrameAnnotator()
        annotated = annotator.annotate(image, detections)
        assert np.array_equal(image, snapshot)
        assert annotated.shape == image.shape
        assert not np.array_equal(annotated, image)
    finally:
        detector.close()
