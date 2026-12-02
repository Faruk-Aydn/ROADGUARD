"""Real-weights smoke test for the interim fusion config (needs local weights)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.config import PipelineConfig
from roadguard_vision.detectors.fusion import FusionDetector, load_fusion_config

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "vision" / "configs" / "fusion_interim_e1.yaml"
SAMPLE = REPO / "data" / "samples" / "rdd2022_showcase.jpg"


@pytest.mark.hardware
def test_interim_fusion_loads_verified_weights_and_detects() -> None:
    cfg = load_fusion_config(CONFIG)
    for member in cfg.members:
        weights = Path(member.weights)
        weights = weights if weights.is_absolute() else REPO / weights
        if not weights.is_file():
            pytest.skip(f"weights not available: {weights}")
    detector = FusionDetector.from_config(
        cfg, base_dir=REPO, pipeline_config=PipelineConfig(device="cpu")
    )
    detector.load()  # verifies SHA256 and class names of every member
    try:
        image = cv2.imdecode(np.fromfile(str(SAMPLE), dtype=np.uint8), cv2.IMREAD_COLOR)
        detector.set_confidence_threshold(0.25)
        dets = detector.detect(image)
        assert all(d.raw_class_name in detector.model_names.values() for d in dets)
        assert len(set(detector.model_names)) == 4
    finally:
        detector.close()
