"""Matching and sweep logic for per-class threshold tuning."""

import numpy as np
import pytest

from scripts.model_evaluation import tune_class_thresholds as t


def test_greedy_matching_prefers_confident_and_respects_class() -> None:
    gt = [(3, np.array([0, 0, 10, 10])), (0, np.array([20, 20, 30, 30]))]
    preds = [
        (3, 0.4, np.array([0, 0, 10, 10])),  # duplicate, lower confidence -> FP
        (3, 0.9, np.array([1, 1, 10, 10])),  # matches pothole
        (3, 0.8, np.array([20, 20, 30, 30])),  # right box, wrong class -> FP
    ]
    out = t.match_image(preds, gt)
    assert out == [(3, 0.9, True), (3, 0.8, False), (3, 0.4, False)]


def test_sweep_finds_threshold_tradeoff() -> None:
    matches = [(0.9, True), (0.7, True), (0.5, False), (0.3, True), (0.2, False)]
    rows = t.sweep(matches, total_gt=4, thresholds=np.array([0.1, 0.4, 0.8]))
    by_t = {r["threshold"]: r for r in rows}
    assert by_t[0.1]["tp"] == 3 and by_t[0.1]["fp"] == 2
    assert by_t[0.4]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert by_t[0.8]["recall"] == 0.25


def test_tuning_refuses_non_val_split(tmp_path) -> None:
    with pytest.raises(ValueError):
        t.tune(tmp_path / "w.pt", tmp_path, split="internal_test")
