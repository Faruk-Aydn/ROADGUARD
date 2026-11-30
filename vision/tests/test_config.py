"""Unit tests for model class configuration loading and strict validation."""

from pathlib import Path

import pytest

from roadguard_vision.config import (
    ModelClassMismatchError,
    PipelineConfig,
    load_model_classes_config,
    validate_model_names,
)
from roadguard_vision.types import DamageType

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_classes.yaml"


def test_load_default_model_classes_config() -> None:
    cfg = load_model_classes_config(CONFIG_PATH)

    assert cfg.model_id == "dronefreak/rdd2022-yolov8s"
    assert cfg.expected_classes == [
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    ]
    assert cfg.mapping["pothole"].damage_type == DamageType.POTHOLE
    assert cfg.mapping["longitudinal_crack"].damage_type == DamageType.CRACK


def test_validate_model_names_accepts_exact_match() -> None:
    cfg = load_model_classes_config(CONFIG_PATH)
    actual = {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
        3: "pothole",
    }
    assert validate_model_names(cfg, actual) == actual


def test_validate_model_names_rejects_swapped_order() -> None:
    cfg = load_model_classes_config(CONFIG_PATH)
    swapped = {
        0: "transverse_crack",
        1: "longitudinal_crack",
        2: "alligator_crack",
        3: "pothole",
    }
    with pytest.raises(ModelClassMismatchError) as exc_info:
        validate_model_names(cfg, swapped)

    assert exc_info.value.expected[0] == "longitudinal_crack"
    assert exc_info.value.actual[0] == "transverse_crack"


def test_validate_model_names_rejects_missing_or_extra_class() -> None:
    cfg = load_model_classes_config(CONFIG_PATH)

    missing = {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
    }
    with pytest.raises(ModelClassMismatchError):
        validate_model_names(cfg, missing)

    extra = {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
        3: "pothole",
        4: "repair",
    }
    with pytest.raises(ModelClassMismatchError):
        validate_model_names(cfg, extra)


def test_config_rejects_incomplete_rdd_codes(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_classes.yaml"
    bad_yaml.write_text(
        """
model_id: test-model
expected_classes:
  - longitudinal_crack
  - pothole
mapping:
  longitudinal_crack:
    damage_type: CRACK
    rdd_code: D00
  pothole:
    damage_type: POTHOLE
    rdd_code: D40
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        load_model_classes_config(bad_yaml)


def test_pipeline_config_defaults() -> None:
    pipeline = PipelineConfig()
    assert pipeline.confidence_threshold == 0.35
    assert pipeline.min_track_frames == 3
    assert pipeline.imgsz == 640
