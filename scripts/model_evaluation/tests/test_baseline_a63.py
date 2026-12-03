"""Unit tests for A6.3 zero-training baseline evaluation and error-analysis utilities."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.model_evaluation.run_baseline_a63 import (
    box_iou_matrix,
    classify_lighting_bucket,
    classify_size_bucket,
    compute_f1,
    identify_high_risk_split_exclusions,
    load_yolo_gt_boxes,
    match_predictions_for_image,
    write_class_metrics_csv,
    write_leakage_sensitive_yaml,
)


def test_f1_iou_and_bucketing_helpers(tmp_path: Path) -> None:
    assert compute_f1(0.8, 0.5) == round(2 * 0.4 / 1.3, 4)
    assert compute_f1(0.0, 0.0) == 0.0

    a = np.array([[0.0, 0.0, 0.5, 0.5]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]], dtype=np.float32)
    ious = box_iou_matrix(a, b)
    assert ious.shape == (1, 2)
    assert np.isclose(ious[0, 0], 1.0)
    assert np.isclose(ious[0, 1], 0.0)

    assert classify_size_bucket((0.0, 0.0, 0.05, 0.05)) == "small"
    assert classify_size_bucket((0.0, 0.0, 0.15, 0.2)) == "medium"
    assert classify_size_bucket((0.0, 0.0, 0.5, 0.5)) == "large"

    assert classify_lighting_bucket(50.0) == "dark_shadow"
    assert classify_lighting_bucket(120.0) == "normal"
    assert classify_lighting_bucket(200.0) == "bright_glare"

    lbl = tmp_path / "sample.txt"
    lbl.write_text("3 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    gts = load_yolo_gt_boxes(lbl)
    assert len(gts) == 1 and gts[0][0] == 3


def test_match_predictions_tp_fp_misclass_and_low_conf_recovery() -> None:
    gt_boxes = [
        (0, (0.10, 0.10, 0.30, 0.30)),  # matched TP
        (1, (0.40, 0.40, 0.60, 0.60)),  # misclassified as class 2 at >= 0.35
        (3, (0.70, 0.70, 0.90, 0.90)),  # missed at >= 0.35, recovered at 0.22
        (2, (0.10, 0.70, 0.20, 0.80)),  # missed completely
    ]
    preds = [
        (0, 0.80, (0.10, 0.10, 0.30, 0.30)),  # TP
        (2, 0.60, (0.40, 0.40, 0.60, 0.60)),  # misclassification of GT 1
        (3, 0.50, (0.00, 0.00, 0.05, 0.05)),  # FP
        (3, 0.22, (0.70, 0.70, 0.90, 0.90)),  # low-conf recovery for GT 3
    ]
    matched = match_predictions_for_image(
        gt_boxes, preds, prod_conf=0.35, match_iou=0.50
    )

    assert len(matched["tp"]) == 1 and matched["tp"][0]["class_id"] == 0
    assert len(matched["misclassifications"]) == 1
    assert matched["misclassifications"][0]["gt_class_id"] == 1
    assert matched["misclassifications"][0]["pred_class_id"] == 2
    assert len(matched["fp"]) == 1
    assert len(matched["low_conf_recovered"]) == 1
    assert matched["low_conf_recovered"][0]["class_id"] == 3
    assert matched["missed_gt_indices"] == [3]
    assert matched["crowded_flags"] == [True, True, True, True]


def test_leakage_exclusion_and_csv_export(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    for sp in ("train", "val", "internal_test"):
        (ds_root / "images" / sp).mkdir(parents=True)
        (ds_root / "labels" / sp).mkdir(parents=True)

    # Smooth synthetic scene shared across train and val (recompressed copy -> high risk)
    y_norm, x_norm = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
    base = np.clip(
        120 + 70 * np.sin(x_norm * 2.5) + 45 * np.cos(y_norm * 2.0), 0, 255
    ).astype(np.uint8)
    rgb = np.stack([base, base, 255 - base], axis=-1)
    tr_img = ds_root / "images" / "train" / "India_000001.jpg"
    val_dup = ds_root / "images" / "val" / "India_000002.jpg"
    Image.fromarray(rgb, mode="RGB").save(tr_img, format="JPEG", quality=95)
    Image.fromarray(rgb, mode="RGB").resize((48, 48)).save(
        val_dup, format="JPEG", quality=40
    )

    # Distinct scene kept in val & internal_test
    distinct_base = np.clip(
        120 + 80 * np.cos(x_norm * 4.5 + 1.2) - 50 * np.sin(y_norm * 3.0), 0, 255
    ).astype(np.uint8)
    rgb_d = np.stack([distinct_base, 255 - distinct_base, distinct_base], axis=-1)
    Image.fromarray(rgb_d, mode="RGB").save(
        ds_root / "images" / "val" / "Norway_000003.jpg", format="JPEG"
    )
    Image.fromarray(rgb_d, mode="RGB").resize((56, 56)).save(
        ds_root / "images" / "internal_test" / "Norway_000004.jpg", format="JPEG"
    )

    src_yaml = ds_root / "data.yaml"
    src_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/internal_test\n"
        "names:\n  0: longitudinal_crack\n  1: transverse_crack\n  2: alligator_crack\n  3: pothole\n",
        encoding="utf-8",
    )

    exclusions = identify_high_risk_split_exclusions(ds_root)
    assert exclusions["val_excluded_unique"] == 1
    assert exclusions["val_retained_total"] == 1
    assert exclusions["internal_test_excluded_unique"] == 1

    sens_yaml = write_leakage_sensitive_yaml(
        src_yaml, tmp_path / "sens_work", exclusions
    )
    assert sens_yaml.is_file()

    csv_path = write_class_metrics_csv(
        tmp_path / "class_metrics.csv",
        [
            (
                "original",
                "validation_std",
                {
                    "conf": 0.001,
                    "iou": 0.45,
                    "per_class": [
                        {
                            "class_id": 3,
                            "class_name": "pothole",
                            "precision": 0.5,
                            "recall": 0.4,
                            "f1": 0.4444,
                            "ap50": 0.42,
                            "ap50_95": 0.21,
                            "tp": 40,
                            "fp": 40,
                            "fn": 60,
                        }
                    ],
                },
            )
        ],
    )
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["class_name"] == "pothole"
