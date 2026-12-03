"""A6.3 zero-training baseline evaluation, leakage sensitivity, and error analysis runner."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image
from roadguard_vision.config import PipelineConfig, resolve_device

from scripts.model_evaluation.dataset_audit import IMAGE_EXTENSIONS, compute_dhash64
from scripts.model_evaluation.evaluate_model import extract_confusion_counts
from scripts.model_evaluation.model_inspector import (
    DEFAULT_CLASSES_CONFIG,
    DEFAULT_WEIGHTS_PATH,
    inspect_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_YAML = Path(r"C:\RoadGuardData\RDD2022\prepared\rdd2022_yolo\data.yaml")
DEFAULT_LEAKAGE_WORK_DIR = Path(r"C:\RoadGuardData\RDD2022\prepared\a6_3_leakage_eval")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "reports" / "a6-3"

_BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_COUNTRIES = (
    "China_MotorBike",
    "China_Drone",
    "United_States",
    "Norway",
    "Japan",
    "India",
    "Czech",
)


def compute_f1(precision: float, recall: float) -> float:
    """Compute harmonic F1 score from precision and recall."""
    denom = precision + recall
    return round((2.0 * precision * recall / denom) if denom > 0.0 else 0.0, 4)


def country_of_stem(stem: str) -> str:
    """Infer RDD2022 subset/country prefix from image filename stem."""
    for name in _COUNTRIES:
        if stem.startswith(name):
            return name
    return "unknown"


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two `(N, 4)` and `(M, 4)` normalized `xyxy` arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2.T) - np.maximum(ax1, bx1.T))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2.T) - np.maximum(ay1, by1.T))
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-8), 0.0).astype(
        np.float32
    )


def load_yolo_gt_boxes(
    label_path: Path,
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Load ground-truth normalized `(class_id, (x1, y1, x2, y2))` boxes from a YOLO `.txt` file."""
    if not label_path.is_file():
        return []
    out: list[tuple[int, tuple[float, float, float, float]]] = []
    for raw in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = (float(v) for v in parts[1:5])
        x1 = max(0.0, xc - bw / 2.0)
        y1 = max(0.0, yc - bh / 2.0)
        x2 = min(1.0, xc + bw / 2.0)
        y2 = min(1.0, yc + bh / 2.0)
        if x2 > x1 and y2 > y1:
            out.append((cid, (x1, y1, x2, y2)))
    return out


def classify_size_bucket(xyxy: tuple[float, float, float, float]) -> str:
    """Bucket normalized box area into `small (<1%)`, `medium (1-5%)`, or `large (>=5%)`."""
    area = max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])
    if area < 0.01:
        return "small"
    if area < 0.05:
        return "medium"
    return "large"


def classify_lighting_bucket(mean_luma: float) -> str:
    """Bucket grayscale luminance into `dark_shadow`, `normal`, or `bright_glare`."""
    if mean_luma < 75.0:
        return "dark_shadow"
    if mean_luma <= 170.0:
        return "normal"
    return "bright_glare"


def match_predictions_for_image(
    gt_boxes: list[tuple[int, tuple[float, float, float, float]]],
    preds: list[tuple[int, float, tuple[float, float, float, float]]],
    *,
    prod_conf: float = 0.35,
    match_iou: float = 0.50,
) -> dict[str, Any]:
    """Match GT boxes against production (`>=prod_conf`) and low-conf (`<prod_conf`) predictions."""
    prod_preds = sorted(
        [p for p in preds if p[1] >= prod_conf],
        key=lambda item: item[1],
        reverse=True,
    )
    low_preds = sorted(
        [p for p in preds if p[1] < prod_conf],
        key=lambda item: item[1],
        reverse=True,
    )

    gt_matched_by_prod = [False] * len(gt_boxes)
    prod_matched_gt = [-1] * len(prod_preds)

    gt_arr = (
        np.array([b[1] for b in gt_boxes], dtype=np.float32)
        if gt_boxes
        else np.zeros((0, 4), dtype=np.float32)
    )
    prod_arr = (
        np.array([b[2] for b in prod_preds], dtype=np.float32)
        if prod_preds
        else np.zeros((0, 4), dtype=np.float32)
    )
    iou_mat = box_iou_matrix(gt_arr, prod_arr)

    # Pass 1: Same-class TP matching ordered by descending prediction confidence.
    tp_records: list[dict[str, Any]] = []
    for p_idx, (p_cls, p_conf, p_box) in enumerate(prod_preds):
        best_gt = -1
        best_iou = match_iou
        for g_idx, (g_cls, _) in enumerate(gt_boxes):
            if gt_matched_by_prod[g_idx] or g_cls != p_cls:
                continue
            iou_val = float(iou_mat[g_idx, p_idx])
            if iou_val >= best_iou:
                best_iou = iou_val
                best_gt = g_idx
        if best_gt >= 0:
            gt_matched_by_prod[best_gt] = True
            prod_matched_gt[p_idx] = best_gt
            tp_records.append(
                {
                    "gt_idx": best_gt,
                    "class_id": p_cls,
                    "conf": p_conf,
                    "iou": best_iou,
                    "box": p_box,
                }
            )

    # Pass 2: Misclassifications (unmatched pred hitting unmatched GT of a different class) vs FP.
    misclassifications: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    for p_idx, (p_cls, p_conf, p_box) in enumerate(prod_preds):
        if prod_matched_gt[p_idx] >= 0:
            continue
        best_gt = -1
        best_iou = match_iou
        for g_idx, _ in enumerate(gt_boxes):
            if gt_matched_by_prod[g_idx]:
                continue
            iou_val = float(iou_mat[g_idx, p_idx])
            if iou_val >= best_iou:
                best_iou = iou_val
                best_gt = g_idx
        if best_gt >= 0:
            gt_matched_by_prod[best_gt] = True
            prod_matched_gt[p_idx] = best_gt
            misclassifications.append(
                {
                    "gt_idx": best_gt,
                    "gt_class_id": gt_boxes[best_gt][0],
                    "pred_class_id": p_cls,
                    "conf": p_conf,
                    "iou": best_iou,
                    "box": p_box,
                }
            )
        else:
            false_positives.append({"class_id": p_cls, "conf": p_conf, "box": p_box})

    # Pass 3: Check unmatched GTs against low-confidence predictions (`low_conf <= conf < prod_conf`).
    low_arr = (
        np.array([b[2] for b in low_preds], dtype=np.float32)
        if low_preds
        else np.zeros((0, 4), dtype=np.float32)
    )
    low_iou_mat = box_iou_matrix(gt_arr, low_arr)
    low_used = [False] * len(low_preds)
    low_conf_recovered: list[dict[str, Any]] = []
    missed_gt_indices: list[int] = []

    for g_idx, (g_cls, _) in enumerate(gt_boxes):
        if gt_matched_by_prod[g_idx]:
            continue
        best_low = -1
        best_iou = match_iou
        for l_idx, (l_cls, _, _) in enumerate(low_preds):
            if low_used[l_idx] or l_cls != g_cls:
                continue
            iou_val = float(low_iou_mat[g_idx, l_idx])
            if iou_val >= best_iou:
                best_iou = iou_val
                best_low = l_idx
        if best_low >= 0:
            low_used[best_low] = True
            low_conf_recovered.append(
                {
                    "gt_idx": g_idx,
                    "class_id": g_cls,
                    "conf": low_preds[best_low][1],
                    "iou": best_iou,
                    "box": low_preds[best_low][2],
                }
            )
        else:
            missed_gt_indices.append(g_idx)

    # Identify crowded GTs (image >= 4 GTs or pairwise GT IoU >= 0.10).
    gt_self_iou = box_iou_matrix(gt_arr, gt_arr)
    crowded_flags: list[bool] = []
    for g_idx in range(len(gt_boxes)):
        max_other = 0.0
        for j_idx in range(len(gt_boxes)):
            if g_idx != j_idx:
                max_other = max(max_other, float(gt_self_iou[g_idx, j_idx]))
        crowded_flags.append(len(gt_boxes) >= 4 or max_other >= 0.10)

    return {
        "tp": tp_records,
        "fp": false_positives,
        "misclassifications": misclassifications,
        "low_conf_recovered": low_conf_recovered,
        "missed_gt_indices": missed_gt_indices,
        "gt_matched_by_prod": gt_matched_by_prod,
        "crowded_flags": crowded_flags,
    }


def _copy_if_exists(src: Path | None, dest: Path) -> str | None:
    if src is None or not src.is_file():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(dest)


def run_val_evaluation(
    model: Any,
    *,
    data_yaml_path: Path,
    split: str,
    imgsz: int,
    conf: float,
    iou: float,
    batch: int,
    workers: int,
    device: str,
    work_dir: Path,
    run_name: str,
    copy_plots_prefix: str | None,
    reports_dir: Path,
) -> dict[str, Any]:
    """Run Ultralytics `model.val` and return structured overall, per-class, and plot metadata."""
    metrics = model.val(
        data=str(data_yaml_path),
        split=split,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        batch=batch,
        workers=workers,
        device=device,
        plots=True,
        save_json=False,
        verbose=False,
        project=str(work_dir),
        name=run_name,
        exist_ok=True,
    )
    box = metrics.box
    raw_names = getattr(metrics, "names", None) or getattr(model, "names", {})
    class_names = {int(k): str(v) for k, v in dict(raw_names).items()}

    conf_matrix = getattr(metrics, "confusion_matrix", None)
    if conf_matrix is not None and getattr(conf_matrix, "matrix", None) is not None:
        counts_by_cid = extract_confusion_counts(conf_matrix.matrix, class_names)
    else:
        counts_by_cid = {cid: (0, 0, 0) for cid in class_names}

    per_class: list[dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for idx, cid in enumerate(sorted(class_names)):
        cname = class_names[cid]
        if hasattr(box, "class_result"):
            p_c, r_c, ap50_c, ap_c = box.class_result(idx)
        else:
            p_c = float(box.p[idx]) if len(box.p) > idx else 0.0
            r_c = float(box.r[idx]) if len(box.r) > idx else 0.0
            ap50_c = float(box.ap50[idx]) if len(box.ap50) > idx else 0.0
            ap_c = float(box.ap[idx]) if len(box.ap) > idx else 0.0

        tp, fp, fn = counts_by_cid.get(cid, (0, 0, 0))
        total_tp += tp
        total_fp += fp
        total_fn += fn

        p_round = round(float(p_c), 4)
        r_round = round(float(r_c), 4)
        per_class.append(
            {
                "class_id": cid,
                "class_name": cname,
                "precision": p_round,
                "recall": r_round,
                "f1": compute_f1(p_round, r_round),
                "ap50": round(float(ap50_c), 4),
                "ap50_95": round(float(ap_c), 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    mp = round(float(box.mp), 4)
    mr = round(float(box.mr), 4)
    save_dir = (
        Path(metrics.save_dir)
        if getattr(metrics, "save_dir", None) is not None
        else None
    )
    copied_plots: dict[str, str] = {}

    if copy_plots_prefix is not None and save_dir is not None and save_dir.is_dir():
        prefix = f"{copy_plots_prefix}_" if copy_plots_prefix else ""
        plot_map = {
            "confusion_matrix": (
                save_dir / "confusion_matrix.png",
                reports_dir / f"{prefix}confusion_matrix.png",
            ),
            "normalized_confusion_matrix": (
                save_dir / "confusion_matrix_normalized.png",
                reports_dir / f"{prefix}normalized_confusion_matrix.png",
            ),
            "pr_curve": (
                save_dir / "BoxPR_curve.png",
                reports_dir / f"{prefix}pr_curve.png",
            ),
            "f1_curve": (
                save_dir / "BoxF1_curve.png",
                reports_dir / f"{prefix}f1_curve.png",
            ),
        }
        for key, (src_p, dst_p) in plot_map.items():
            copied = _copy_if_exists(src_p, dst_p)
            if copied:
                copied_plots[key] = copied
        if not copy_plots_prefix and "pr_curve" in copied_plots:
            extra_pr = _copy_if_exists(
                Path(copied_plots["pr_curve"]),
                reports_dir / "precision_recall_curve.png",
            )
            if extra_pr:
                copied_plots["precision_recall_curve"] = extra_pr

    speed_ms = {
        k: round(float(v), 3) for k, v in dict(getattr(metrics, "speed", {})).items()
    }
    return {
        "split": split,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "precision": mp,
        "recall": mr,
        "f1": compute_f1(mp, mr),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "speed_ms": speed_ms,
        "per_class": per_class,
        "plots": copied_plots,
    }


def _gray64_flat(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32).reshape(-1)


def _pearson_and_mae(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mae = float(np.mean(np.abs(a - b)))
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    denom = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
    corr = (
        float(np.sum(ac * bc) / denom) if denom > 1e-8 else (1.0 if mae < 1e-6 else 0.0)
    )
    return mae, corr


def _hamming_u64(hash_val: int, candidates: np.ndarray) -> np.ndarray:
    xor_vals = np.bitwise_xor(candidates, np.uint64(hash_val))
    byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
    return _BYTE_POPCOUNT[byte_view].sum(axis=1, dtype=np.int32)


def identify_high_risk_split_exclusions(
    dataset_root: Path,
    *,
    dhash_threshold: int = 6,
    corr_threshold: float = 0.85,
    mae_threshold: float = 20.0,
) -> dict[str, Any]:
    """Identify unique validation/internal_test images involved in high-risk cross-split candidates."""
    split_dirs = {
        "train": dataset_root / "images" / "train",
        "val": dataset_root / "images" / "val",
        "internal_test": dataset_root / "images" / "internal_test",
    }
    split_items: dict[str, list[dict[str, Any]]] = {}
    for sp, sp_dir in split_dirs.items():
        items: list[dict[str, Any]] = []
        for p in sorted(sp_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                dh = compute_dhash64(p)
                items.append(
                    {
                        "name": p.name,
                        "country": country_of_stem(p.stem),
                        "path": str(p),
                        "dhash": dh if dh is not None else 0,
                    }
                )
        split_items[sp] = items

    pixel_cache: dict[str, np.ndarray] = {}

    def _get_pix(p_str: str) -> np.ndarray:
        if p_str not in pixel_cache:
            pixel_cache[p_str] = _gray64_flat(Path(p_str))
        return pixel_cache[p_str]

    def _high_risk_against(
        target_sp: str, ref_splits: tuple[str, ...]
    ) -> tuple[set[str], int]:
        excluded: set[str] = set()
        pair_count = 0
        tgt_list = split_items[target_sp]
        for ref_sp in ref_splits:
            ref_list = split_items[ref_sp]
            ref_hashes = np.array([x["dhash"] for x in ref_list], dtype=np.uint64)
            for tgt in tgt_list:
                dists = _hamming_u64(tgt["dhash"], ref_hashes)
                hits = np.flatnonzero(dists <= dhash_threshold)
                for idx in hits:
                    ref_item = ref_list[int(idx)]
                    if tgt["country"] != ref_item["country"]:
                        continue
                    mae, corr = _pearson_and_mae(
                        _get_pix(tgt["path"]), _get_pix(ref_item["path"])
                    )
                    if corr >= corr_threshold and mae <= mae_threshold:
                        pair_count += 1
                        excluded.add(tgt["path"])
        return excluded, pair_count

    val_excluded, val_high_risk_pairs = _high_risk_against("val", ("train",))
    test_excluded, test_high_risk_pairs = _high_risk_against(
        "internal_test", ("train", "val")
    )

    return {
        "criteria": {
            "same_country": True,
            "dhash_hamming_lte": dhash_threshold,
            "gray64_pearson_r_gte": corr_threshold,
            "gray64_mae_lte": mae_threshold,
        },
        "train_total": len(split_items["train"]),
        "val_original_total": len(split_items["val"]),
        "val_excluded_unique": len(val_excluded),
        "val_retained_total": len(split_items["val"]) - len(val_excluded),
        "val_high_risk_pairs_vs_train": val_high_risk_pairs,
        "val_excluded_paths": sorted(val_excluded),
        "val_retained_paths": [
            x["path"] for x in split_items["val"] if x["path"] not in val_excluded
        ],
        "internal_test_original_total": len(split_items["internal_test"]),
        "internal_test_excluded_unique": len(test_excluded),
        "internal_test_retained_total": len(split_items["internal_test"])
        - len(test_excluded),
        "internal_test_high_risk_pairs_vs_train_or_val": test_high_risk_pairs,
        "internal_test_excluded_paths": sorted(test_excluded),
        "internal_test_retained_paths": [
            x["path"]
            for x in split_items["internal_test"]
            if x["path"] not in test_excluded
        ],
    }


def write_resolved_eval_yaml(source_yaml_path: Path, work_dir: Path) -> Path:
    """Resolve relative `path` entries in `data.yaml` without mutating the source dataset file."""
    work_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = yaml.safe_load(source_yaml_path.read_text(encoding="utf-8"))
    raw_root = str(src_cfg.get("path") or ".")
    root_candidate = Path(raw_root)
    resolved_root = (
        root_candidate.resolve()
        if root_candidate.is_absolute()
        else (source_yaml_path.parent / root_candidate).resolve()
    )
    resolved_cfg = {
        **src_cfg,
        "path": str(resolved_root),
    }
    out_yaml = work_dir / "original_resolved_data.yaml"
    out_yaml.write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out_yaml


def write_leakage_sensitive_yaml(
    source_yaml_path: Path,
    leakage_work_dir: Path,
    exclusions: dict[str, Any],
) -> Path:
    """Create temporary `.txt` file-list splits outside `rdd2022_yolo` for A6.3.3 sensitivity run."""
    leakage_work_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = yaml.safe_load(source_yaml_path.read_text(encoding="utf-8"))
    val_txt = leakage_work_dir / "val_leakage_sensitive.txt"
    test_txt = leakage_work_dir / "internal_test_leakage_sensitive.txt"
    val_txt.write_text(
        "\n".join(exclusions["val_retained_paths"]) + "\n", encoding="utf-8"
    )
    test_txt.write_text(
        "\n".join(exclusions["internal_test_retained_paths"]) + "\n",
        encoding="utf-8",
    )

    sens_cfg = {
        "path": str(source_yaml_path.parent),
        "train": src_cfg["train"],
        "val": str(val_txt),
        "test": str(test_txt),
        "names": src_cfg["names"],
    }
    sens_yaml = leakage_work_dir / "leakage_sensitive_data.yaml"
    sens_yaml.write_text(
        yaml.safe_dump(sens_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return sens_yaml


def _render_error_sample_image(
    orig_bgr: np.ndarray,
    gt_boxes: list[tuple[int, tuple[float, float, float, float]]],
    preds: list[tuple[int, float, tuple[float, float, float, float]]],
    class_names: dict[int, str],
    out_path: Path,
    *,
    prod_conf: float = 0.35,
) -> str:
    canvas = orig_bgr.copy()
    h, w = canvas.shape[:2]
    scale = min(1.0, 1024.0 / max(1, w))
    if scale < 1.0:
        canvas = cv2.resize(canvas, (round(w * scale), round(h * scale)))
    ch, cw = canvas.shape[:2]

    # Ground truth in bright green
    for cid, (x1, y1, x2, y2) in gt_boxes:
        p1 = (int(x1 * cw), int(y1 * ch))
        p2 = (int(x2 * cw), int(y2 * ch))
        cv2.rectangle(canvas, p1, p2, (0, 220, 0), 2)
        cv2.putText(
            canvas,
            f"GT:{class_names.get(cid, cid)}",
            (p1[0], max(18, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
        )

    # Predictions: cyan for >=prod_conf, amber for low-conf
    for cid, conf_val, (x1, y1, x2, y2) in preds:
        color = (255, 190, 0) if conf_val >= prod_conf else (0, 180, 255)
        tag = f"P:{class_names.get(cid, cid)} {conf_val:.2f}"
        p1 = (int(x1 * cw), int(y1 * ch))
        p2 = (int(x2 * cw), int(y2 * ch))
        cv2.rectangle(canvas, p1, p2, color, 2)
        cv2.putText(
            canvas,
            tag,
            (p1[0], min(ch - 6, p2[1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        out_path.write_bytes(buf.tobytes())
    return str(out_path)


def run_validation_error_analysis(
    model: Any,
    *,
    images_dir: Path,
    labels_dir: Path,
    samples_dir: Path,
    class_names: dict[int, str],
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cuda:0",
    prod_conf: float = 0.35,
    low_conf: float = 0.15,
    iou_nms: float = 0.45,
) -> dict[str, Any]:
    """Run error triage on `validation` images and save sample failure/success visualizations."""
    totals = Counter()
    per_class = {cid: Counter() for cid in sorted(class_names)}
    confusion_pairs: Counter[str] = Counter()
    size_stats: dict[str, Counter[str]] = defaultdict(Counter)
    crowd_stats: dict[str, Counter[str]] = defaultdict(Counter)
    lighting_stats: dict[str, Counter[str]] = defaultdict(Counter)

    best_success_by_cls: dict[int, tuple[float, dict[str, Any]]] = {}
    worst_failure_by_cls: dict[int, tuple[int, dict[str, Any]]] = {}
    saved_samples: list[dict[str, Any]] = []

    results_iter = model.predict(
        source=str(images_dir),
        stream=True,
        conf=low_conf,
        iou=iou_nms,
        imgsz=imgsz,
        batch=batch,
        device=device,
        verbose=False,
    )

    for res in results_iter:
        img_path = Path(res.path)
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        gt_boxes = load_yolo_gt_boxes(lbl_path)
        orig_bgr = res.orig_img
        mean_luma = float(np.mean(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)))
        light_bucket = classify_lighting_bucket(mean_luma)

        preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxyn = res.boxes.xyxyn.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clses = res.boxes.cls.cpu().numpy().astype(int)
            for b_row, c_val, cls_id in zip(xyxyn, confs, clses, strict=True):
                preds.append(
                    (
                        int(cls_id),
                        float(c_val),
                        (
                            float(b_row[0]),
                            float(b_row[1]),
                            float(b_row[2]),
                            float(b_row[3]),
                        ),
                    )
                )

        matched = match_predictions_for_image(
            gt_boxes, preds, prod_conf=prod_conf, match_iou=0.50
        )

        totals["images_evaluated"] += 1
        totals["gt_boxes"] += len(gt_boxes)
        totals["prod_predictions"] += sum(1 for p in preds if p[1] >= prod_conf)
        totals["low_conf_predictions"] += sum(1 for p in preds if p[1] < prod_conf)
        totals["tp"] += len(matched["tp"])
        totals["fp"] += len(matched["fp"])
        totals["misclassifications"] += len(matched["misclassifications"])
        totals["low_conf_recovered"] += len(matched["low_conf_recovered"])
        totals["missed_fn_even_at_low_conf"] += len(matched["missed_gt_indices"])

        low_rec_gts = {item["gt_idx"] for item in matched["low_conf_recovered"]}
        miscls_gts = {item["gt_idx"] for item in matched["misclassifications"]}

        for g_idx, (cid, xyxy) in enumerate(gt_boxes):
            is_tp = matched["gt_matched_by_prod"][g_idx] and g_idx not in miscls_gts
            s_bucket = classify_size_bucket(xyxy)
            c_bucket = (
                "crowded_or_overlapping"
                if matched["crowded_flags"][g_idx]
                else "isolated"
            )

            per_class[cid]["gt"] += 1
            size_stats[s_bucket]["gt"] += 1
            crowd_stats[c_bucket]["gt"] += 1
            lighting_stats[light_bucket]["gt"] += 1

            if is_tp:
                per_class[cid]["tp"] += 1
                size_stats[s_bucket]["tp"] += 1
                crowd_stats[c_bucket]["tp"] += 1
                lighting_stats[light_bucket]["tp"] += 1
            else:
                per_class[cid]["fn_at_prod"] += 1
                if g_idx in low_rec_gts:
                    per_class[cid]["low_conf_near_miss"] += 1

        for item in matched["fp"]:
            per_class[item["class_id"]]["fp"] += 1
        for item in matched["misclassifications"]:
            gt_name = class_names.get(item["gt_class_id"], str(item["gt_class_id"]))
            pr_name = class_names.get(item["pred_class_id"], str(item["pred_class_id"]))
            confusion_pairs[f"{gt_name}->{pr_name}"] += 1

        # Candidate selection for saved visual examples (clean 1 success + 1 failure per class)
        for tp in matched["tp"]:
            cid = tp["class_id"]
            if len(matched["fp"]) == 0 and len(matched["missed_gt_indices"]) == 0:
                score = tp["conf"]
                if (
                    cid not in best_success_by_cls
                    or score > best_success_by_cls[cid][0]
                ):
                    best_success_by_cls[cid] = (
                        score,
                        {
                            "kind": "success",
                            "class_name": class_names[cid],
                            "image_name": img_path.name,
                            "orig_bgr": orig_bgr,
                            "gt_boxes": gt_boxes,
                            "preds": preds,
                            "mean_luma": round(mean_luma, 1),
                            "note": f"TP conf={tp['conf']:.3f}, IoU={tp['iou']:.2f}",
                        },
                    )

        miss_set = set(matched["missed_gt_indices"]) | low_rec_gts
        for cid in sorted(class_names):
            cls_misses = sum(1 for g_idx in miss_set if gt_boxes[g_idx][0] == cid)
            cls_fps = sum(1 for item in matched["fp"] if item["class_id"] == cid)
            cls_miscls = sum(
                1
                for item in matched["misclassifications"]
                if item["gt_class_id"] == cid
            )
            err_score = cls_misses * 3 + cls_miscls * 2 + cls_fps
            if err_score > 0 and (
                cid not in worst_failure_by_cls
                or err_score > worst_failure_by_cls[cid][0]
            ):
                worst_failure_by_cls[cid] = (
                    err_score,
                    {
                        "kind": "failure",
                        "class_name": class_names[cid],
                        "image_name": img_path.name,
                        "orig_bgr": orig_bgr,
                        "gt_boxes": gt_boxes,
                        "preds": preds,
                        "mean_luma": round(mean_luma, 1),
                        "note": f"misses={cls_misses}, miscls={cls_miscls}, fp={cls_fps}",
                    },
                )

    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    for cid in sorted(class_names):
        for bucket in (best_success_by_cls, worst_failure_by_cls):
            if cid not in bucket:
                continue
            item = bucket[cid][1]
            fname = f"{item['class_name']}_{item['kind']}_{item['image_name']}"
            saved_path = _render_error_sample_image(
                item["orig_bgr"],
                item["gt_boxes"],
                item["preds"],
                class_names,
                samples_dir / fname,
                prod_conf=prod_conf,
            )
            saved_samples.append(
                {
                    "class_name": item["class_name"],
                    "kind": item["kind"],
                    "source_image": item["image_name"],
                    "mean_luma": item["mean_luma"],
                    "note": item["note"],
                    "output_file": saved_path,
                }
            )

    def _finalize_bucket(bucket_map: dict[str, Counter[str]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, ctr in sorted(bucket_map.items()):
            gt = ctr["gt"]
            tp = ctr["tp"]
            out[key] = {
                "gt_boxes": gt,
                "tp_at_prod": tp,
                "recall_at_prod": round(tp / gt, 4) if gt > 0 else None,
            }
        return out

    return {
        "prod_conf_threshold": prod_conf,
        "low_conf_threshold": low_conf,
        "match_iou": 0.50,
        "totals": dict(totals),
        "per_class": {
            class_names[cid]: dict(per_class[cid]) for cid in sorted(class_names)
        },
        "misclassification_pairs": dict(confusion_pairs.most_common()),
        "by_size_bucket": _finalize_bucket(size_stats),
        "by_crowd_bucket": _finalize_bucket(crowd_stats),
        "by_lighting_bucket": _finalize_bucket(lighting_stats),
        "saved_samples": saved_samples,
    }


def write_class_metrics_csv(
    csv_path: Path,
    rows: list[tuple[str, str, dict[str, Any]]],
) -> Path:
    """Write combined class-level baseline metrics CSV (`experiment,split,class_id,...`)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment",
        "split",
        "conf",
        "iou",
        "class_id",
        "class_name",
        "precision",
        "recall",
        "f1",
        "ap50",
        "ap50_95",
        "tp",
        "fp",
        "fn",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for experiment, split_label, block in rows:
            for cls_row in block["per_class"]:
                writer.writerow(
                    {
                        "experiment": experiment,
                        "split": split_label,
                        "conf": block["conf"],
                        "iou": block["iou"],
                        **cls_row,
                    }
                )
    return csv_path


def run_full_a63_evaluation(
    *,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    data_yaml_path: Path = DEFAULT_DATA_YAML,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    leakage_work_dir: Path = DEFAULT_LEAKAGE_WORK_DIR,
    imgsz: int = 640,
    iou: float = 0.45,
    batch: int = 8,
    workers: int = 2,
    device: str = "auto",
) -> dict[str, Any]:
    """Execute A6.3.1 pre-flight, A6.3.2 Original Baseline, A6.3.3 Leakage Sensitivity, and A6.3.4 Error Analysis."""
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    val_work_dir = leakage_work_dir / "ultralytics_runs"
    val_work_dir.mkdir(parents=True, exist_ok=True)

    inspection = inspect_model(weights_path, DEFAULT_CLASSES_CONFIG)
    if not inspection.weights_exists or not inspection.classes_match_config:
        raise RuntimeError(
            f"A6.3.1 ön kontrol başarısız: weights_exists={inspection.weights_exists}"
        )

    resolved_dev = resolve_device(device)
    model = YOLO(str(weights_path))
    class_names = {int(k): str(v) for k, v in inspection.class_names.items()}
    eval_data_yaml = write_resolved_eval_yaml(data_yaml_path, leakage_work_dir)

    # A6.3.2: Original Baseline (validation + internal_test) at conf=0.001 (standard mAP) & conf=0.35 (prod)
    orig_cache_path = leakage_work_dir / "stage_cache_orig.json"
    if orig_cache_path.is_file():
        print("[A6.3.2] Loaded Original Baseline from stage cache.", flush=True)
        orig_cache = json.loads(orig_cache_path.read_text(encoding="utf-8"))
        orig_val_std = orig_cache["validation_standard"]
        orig_val_prod = orig_cache["validation_production_conf_035"]
        orig_test_std = orig_cache["internal_test_standard"]
        orig_test_prod = orig_cache["internal_test_production_conf_035"]
    else:
        print("[A6.3.2] Running Original Validation (conf=0.001)...", flush=True)
        orig_val_std = run_val_evaluation(
            model,
            data_yaml_path=eval_data_yaml,
            split="val",
            imgsz=imgsz,
            conf=0.001,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="orig_val_std",
            copy_plots_prefix="",
            reports_dir=output_dir,
        )
        print(f"[A6.3.2] Original Val Std mAP50={orig_val_std['map50']}", flush=True)
        orig_val_prod = run_val_evaluation(
            model,
            data_yaml_path=eval_data_yaml,
            split="val",
            imgsz=imgsz,
            conf=0.35,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="orig_val_prod",
            copy_plots_prefix="prod_val",
            reports_dir=output_dir,
        )
        print(
            f"[A6.3.2] Original Val Prod(0.35) P={orig_val_prod['precision']} R={orig_val_prod['recall']}",
            flush=True,
        )
        orig_test_std = run_val_evaluation(
            model,
            data_yaml_path=eval_data_yaml,
            split="test",
            imgsz=imgsz,
            conf=0.001,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="orig_test_std",
            copy_plots_prefix="internal_test",
            reports_dir=output_dir,
        )
        print(
            f"[A6.3.2] Original InternalTest Std mAP50={orig_test_std['map50']}",
            flush=True,
        )
        orig_test_prod = run_val_evaluation(
            model,
            data_yaml_path=eval_data_yaml,
            split="test",
            imgsz=imgsz,
            conf=0.35,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="orig_test_prod",
            copy_plots_prefix="prod_internal_test",
            reports_dir=output_dir,
        )
        print(
            f"[A6.3.2] Original InternalTest Prod(0.35) P={orig_test_prod['precision']} R={orig_test_prod['recall']}",
            flush=True,
        )
        orig_cache_path.write_text(
            json.dumps(
                {
                    "validation_standard": orig_val_std,
                    "validation_production_conf_035": orig_val_prod,
                    "internal_test_standard": orig_test_std,
                    "internal_test_production_conf_035": orig_test_prod,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        gc.collect()

    # A6.3.3: Leakage-Sensitive Baseline (separate experiment; original dataset untouched)
    exclusions_cache_path = leakage_work_dir / "stage_cache_exclusions.json"
    if exclusions_cache_path.is_file():
        print("[A6.3.3] Loaded high-risk exclusions from stage cache.", flush=True)
        exclusions = json.loads(exclusions_cache_path.read_text(encoding="utf-8"))
        sens_yaml = write_leakage_sensitive_yaml(
            data_yaml_path, leakage_work_dir, exclusions
        )
    else:
        print("[A6.3.3] Identifying high-risk cross-split exclusions...", flush=True)
        exclusions = identify_high_risk_split_exclusions(data_yaml_path.parent)
        sens_yaml = write_leakage_sensitive_yaml(
            data_yaml_path, leakage_work_dir, exclusions
        )
        exclusions_cache_path.write_text(
            json.dumps(exclusions, indent=2), encoding="utf-8"
        )
    print(
        f"[A6.3.3] Exclusions: val={exclusions['val_excluded_unique']}, "
        f"internal_test={exclusions['internal_test_excluded_unique']}",
        flush=True,
    )

    sens_cache_path = leakage_work_dir / "stage_cache_sens.json"
    if sens_cache_path.is_file():
        print("[A6.3.3] Loaded Leakage-Sensitive metrics from stage cache.", flush=True)
        sens_cache = json.loads(sens_cache_path.read_text(encoding="utf-8"))
        sens_val_std = sens_cache["validation_standard"]
        sens_val_prod = sens_cache["validation_production_conf_035"]
        sens_test_std = sens_cache["internal_test_standard"]
        sens_test_prod = sens_cache["internal_test_production_conf_035"]
    else:
        sens_val_std = run_val_evaluation(
            model,
            data_yaml_path=sens_yaml,
            split="val",
            imgsz=imgsz,
            conf=0.001,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="sens_val_std",
            copy_plots_prefix=None,
            reports_dir=output_dir,
        )
        sens_val_prod = run_val_evaluation(
            model,
            data_yaml_path=sens_yaml,
            split="val",
            imgsz=imgsz,
            conf=0.35,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="sens_val_prod",
            copy_plots_prefix=None,
            reports_dir=output_dir,
        )
        sens_test_std = run_val_evaluation(
            model,
            data_yaml_path=sens_yaml,
            split="test",
            imgsz=imgsz,
            conf=0.001,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="sens_test_std",
            copy_plots_prefix=None,
            reports_dir=output_dir,
        )
        sens_test_prod = run_val_evaluation(
            model,
            data_yaml_path=sens_yaml,
            split="test",
            imgsz=imgsz,
            conf=0.35,
            iou=iou,
            batch=batch,
            workers=workers,
            device=resolved_dev,
            work_dir=val_work_dir,
            run_name="sens_test_prod",
            copy_plots_prefix=None,
            reports_dir=output_dir,
        )
        sens_cache_path.write_text(
            json.dumps(
                {
                    "validation_standard": sens_val_std,
                    "validation_production_conf_035": sens_val_prod,
                    "internal_test_standard": sens_test_std,
                    "internal_test_production_conf_035": sens_test_prod,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[A6.3.3] Sensitive mAP50 val={sens_val_std['map50']}, test={sens_test_std['map50']}",
            flush=True,
        )
        gc.collect()

    # A6.3.4: Visual Error Analysis on Original Validation
    print(
        "[A6.3.4] Running streaming error analysis on validation split...", flush=True
    )
    err_summary = run_validation_error_analysis(
        model,
        images_dir=data_yaml_path.parent / "images" / "val",
        labels_dir=data_yaml_path.parent / "labels" / "val",
        samples_dir=output_dir / "error_samples",
        class_names=class_names,
        imgsz=imgsz,
        batch=batch,
        device=resolved_dev,
        prod_conf=0.35,
        low_conf=0.15,
        iou_nms=iou,
    )

    eval_config = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "weights_path": str(weights_path),
        "weights_sha256": inspection.sha256,
        "architecture": inspection.architecture,
        "parameter_count": inspection.parameter_count,
        "class_names": inspection.class_names,
        "dataset_yaml": str(data_yaml_path),
        "production_config": PipelineConfig().model_dump(),
        "evaluation_settings": {
            "imgsz": imgsz,
            "iou": iou,
            "batch": batch,
            "workers": workers,
            "device": resolved_dev,
            "standard_curve_conf": 0.001,
            "production_operating_conf": 0.35,
            "error_analysis_low_conf": 0.15,
        },
        "leakage_sensitive_exclusions": {
            key: val for key, val in exclusions.items() if not key.endswith("_paths")
        },
    }
    (output_dir / "evaluation_config.json").write_text(
        json.dumps(eval_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metrics_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "weights_sha256": inspection.sha256,
        "original_baseline": {
            "validation_standard": orig_val_std,
            "validation_production_conf_035": orig_val_prod,
            "internal_test_standard": orig_test_std,
            "internal_test_production_conf_035": orig_test_prod,
        },
        "leakage_sensitive_baseline": {
            "exclusion_summary": eval_config["leakage_sensitive_exclusions"],
            "validation_standard": sens_val_std,
            "validation_production_conf_035": sens_val_prod,
            "internal_test_standard": sens_test_std,
            "internal_test_production_conf_035": sens_test_prod,
        },
    }
    (output_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "error_analysis_summary.json").write_text(
        json.dumps(err_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_class_metrics_csv(
        output_dir / "class_metrics.csv",
        [
            ("original", "validation_std", orig_val_std),
            ("original", "validation_prod_035", orig_val_prod),
            ("original", "internal_test_std", orig_test_std),
            ("original", "internal_test_prod_035", orig_test_prod),
            ("leakage_sensitive", "validation_std", sens_val_std),
            ("leakage_sensitive", "validation_prod_035", sens_val_prod),
            ("leakage_sensitive", "internal_test_std", sens_test_std),
            ("leakage_sensitive", "internal_test_prod_035", sens_test_prod),
        ],
    )
    return metrics_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for A6.3 baseline evaluation."""
    parser = argparse.ArgumentParser(
        description="RoadGuard A6.3 sıfır-eğitim baseline değerlendirmesi."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for A6.3 evaluation."""
    args = parse_args(argv)
    payload = run_full_a63_evaluation(
        weights_path=args.weights,
        data_yaml_path=args.data,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        iou=args.iou,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
    )
    ob = payload["original_baseline"]
    print(
        "ORIG VAL STD mAP50=",
        ob["validation_standard"]["map50"],
        "ORIG TEST STD mAP50=",
        ob["internal_test_standard"]["map50"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
