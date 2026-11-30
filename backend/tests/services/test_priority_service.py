"""Unit tests for PriorityService loaded from config/priority.yaml."""

from pathlib import Path

import pytest

from app.models.enums import DamageType, PriorityLevel
from app.services.priority_service import PriorityConfigError, PriorityService

REPO_ROOT = Path(__file__).resolve().parents[3]
PRIORITY_YAML_PATH = REPO_ROOT / "config" / "priority.yaml"


def test_priority_scores_all_rdd_classes_deterministically_with_normalized_weights() -> None:
    svc = PriorityService.from_yaml(PRIORITY_YAML_PATH)

    pothole = svc.calculate(
        raw_class_name="pothole",
        damage_type=DamageType.POTHOLE,
        confidence=0.92,
        bbox_width=240,
        bbox_height=200,
        frame_width=1280,
        frame_height=720,
    )
    alligator = svc.calculate(
        raw_class_name="alligator_crack",
        damage_type=DamageType.CRACK,
        confidence=0.80,
        bbox_width=120,
        bbox_height=100,
        frame_width=1280,
        frame_height=720,
    )
    longitudinal = svc.calculate(
        raw_class_name="longitudinal_crack",
        damage_type=DamageType.CRACK,
        confidence=0.45,
        bbox_width=40,
        bbox_height=20,
        frame_width=1280,
        frame_height=720,
    )

    assert pothole.score > alligator.score > longitudinal.score
    assert pothole.level == PriorityLevel.CRITICAL
    assert longitudinal.level == PriorityLevel.LOW
    assert pothole.breakdown["confidence_excluded"] is True
    assert pothole.breakdown["confidence_observed"] == 0.92
    assert set(pothole.breakdown["missing_components"]) == {"recurrence", "location"}

    # Identical inputs always yield identical score, level, and breakdown
    pothole_repeat = svc.calculate(
        raw_class_name="pothole",
        damage_type=DamageType.POTHOLE,
        confidence=0.92,
        bbox_width=240,
        bbox_height=200,
        frame_width=1280,
        frame_height=720,
    )
    assert pothole_repeat == pothole


def test_confidence_does_not_inflate_priority_score_and_bounds_are_enforced() -> None:
    svc = PriorityService.from_yaml(PRIORITY_YAML_PATH)

    low_conf = svc.calculate(
        raw_class_name="transverse_crack",
        damage_type=DamageType.CRACK,
        confidence=0.25,
        bbox_width=100,
        bbox_height=50,
        frame_width=1280,
        frame_height=720,
    )
    high_conf = svc.calculate(
        raw_class_name="transverse_crack",
        damage_type=DamageType.CRACK,
        confidence=0.99,
        bbox_width=100,
        bbox_height=50,
        frame_width=1280,
        frame_height=720,
    )
    assert low_conf.score == high_conf.score
    assert low_conf.breakdown["confidence_observed"] == 0.25
    assert high_conf.breakdown["confidence_observed"] == 0.99

    # Max size saturates at 100.0 for pothole + max recurrence
    max_case = svc.calculate(
        raw_class_name="pothole",
        damage_type=DamageType.POTHOLE,
        confidence=1.0,
        bbox_width=1280,
        bbox_height=720,
        frame_width=1280,
        frame_height=720,
        recurrence_count=10,
    )
    assert 0.0 <= max_case.score <= 100.0
    assert "recurrence" not in max_case.breakdown["missing_components"]

    # Minimum valid 1x1 box
    min_case = svc.calculate(
        raw_class_name="transverse_crack",
        damage_type=DamageType.CRACK,
        confidence=0.0,
        bbox_width=1,
        bbox_height=1,
        frame_width=1920,
        frame_height=1080,
    )
    assert 0.0 <= min_case.score <= 100.0

    with pytest.raises(ValueError):
        svc.calculate(
            raw_class_name="pothole",
            damage_type=DamageType.POTHOLE,
            confidence=1.2,
            bbox_width=10,
            bbox_height=10,
            frame_width=100,
            frame_height=100,
        )


def test_missing_or_invalid_priority_yaml_raises_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(PriorityConfigError):
        PriorityService.from_yaml(tmp_path / "missing_priority.yaml")

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("weights: [unclosed", encoding="utf-8")
    with pytest.raises(PriorityConfigError):
        PriorityService.from_yaml(malformed)

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("version: 1\nweights:\n  severity: 0.5\n", encoding="utf-8")
    with pytest.raises(PriorityConfigError):
        PriorityService.from_yaml(incomplete)
