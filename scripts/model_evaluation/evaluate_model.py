"""Reproducible labeled validation evaluation and confidence threshold sweep for RoadGuard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from roadguard_vision.config import PipelineConfig, resolve_device

from scripts.model_evaluation.dataset_audit import audit_yolo_dataset

DEFAULT_CONF_THRESHOLDS: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Precision, recall, mAP, and confusion counts for one damage class."""

    class_id: int
    class_name: str
    precision: float
    recall: float
    ap50: float
    ap50_95: float
    tp: int
    fp: int
    fn: int


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Full Ultralytics validation metrics on a labeled YOLO dataset split."""

    weights_path: str
    data_yaml_path: str
    split: str
    device: str
    imgsz: int
    conf: float
    iou: float
    precision: float
    recall: float
    map50: float
    map50_95: float
    total_tp: int
    total_fp: int
    total_fn: int
    per_class: tuple[ClassMetrics, ...]
    pothole: ClassMetrics | None
    confusion_matrix_path: str | None
    pr_curve_path: str | None


@dataclass(frozen=True, slots=True)
class ThresholdSweepPoint:
    """Overall and pothole-specific metrics measured at a single confidence threshold."""

    conf: float
    iou: float
    precision: float
    recall: float
    map50: float
    tp: int
    fp: int
    fn: int
    pothole_precision: float | None
    pothole_recall: float | None
    pothole_fp: int | None
    pothole_fn: int | None


@dataclass(frozen=True, slots=True)
class ConfidenceSweepReport:
    """Comparison across multiple confidence thresholds on the same validation split."""

    data_yaml_path: str
    split: str
    imgsz: int
    iou: float
    points: tuple[ThresholdSweepPoint, ...]


def extract_confusion_counts(
    matrix: np.ndarray,
    class_names: dict[int, str],
) -> dict[int, tuple[int, int, int]]:
    """Compute (TP, FP, FN) per class from an Ultralytics confusion matrix.

    Ultralytics object-detection ConfusionMatrix places predictions on rows (axis 1)
    and ground truth on columns (axis 0), with the trailing index reserved for background.
    """
    arr = np.asarray(matrix, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D, got shape {arr.shape}")

    num_classes = len(class_names)
    if arr.shape[0] < num_classes:
        raise ValueError(
            f"Confusion matrix size {arr.shape[0]} is smaller than {num_classes} classes."
        )

    diag = np.diag(arr)
    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)

    counts: dict[int, tuple[int, int, int]] = {}
    for cid in sorted(class_names):
        tp = int(diag[cid])
        fp = int(row_sums[cid] - diag[cid])
        fn = int(col_sums[cid] - diag[cid])
        counts[cid] = (tp, fp, fn)
    return counts


def _default_yolo_loader(weights_path: Path) -> Any:
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def _ensure_labeled_split(data_yaml_path: Path, split: str) -> None:
    audit = audit_yolo_dataset(data_yaml_path)
    split_stats = next((s for s in audit.splits if s.split == split), None)
    if (
        split_stats is None
        or split_stats.image_count == 0
        or split_stats.total_boxes == 0
    ):
        raise ValueError(
            f"'{split}' bölümü etiketli veri içermiyor ({data_yaml_path}). "
            "mAP ve recall yalnızca etiketli validation/test verisinden hesaplanabilir."
        )


def _find_plot_file(save_dir: Path | None, candidates: tuple[str, ...]) -> str | None:
    if save_dir is None or not save_dir.is_dir():
        return None
    for name in candidates:
        candidate = save_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def _run_single_val(
    model: Any,
    *,
    weights_path: Path,
    data_yaml_path: Path,
    split: str,
    imgsz: int,
    conf: float,
    iou: float,
    resolved_device: str,
    plots: bool,
    output_dir: Path | None,
) -> EvaluationResult:
    val_kwargs: dict[str, Any] = {
        "data": str(data_yaml_path),
        "split": split,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "device": resolved_device,
        "plots": plots,
        "save_json": False,
        "verbose": False,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        val_kwargs["project"] = str(output_dir)
        val_kwargs["name"] = f"val_{split}_conf_{conf:.2f}".replace(".", "_")
        val_kwargs["exist_ok"] = True

    metrics = model.val(**val_kwargs)
    box = metrics.box

    raw_names = getattr(metrics, "names", None) or getattr(model, "names", {})
    class_names = {int(k): str(v) for k, v in dict(raw_names).items()}

    conf_matrix = getattr(metrics, "confusion_matrix", None)
    if conf_matrix is not None and getattr(conf_matrix, "matrix", None) is not None:
        counts_by_cid = extract_confusion_counts(conf_matrix.matrix, class_names)
    else:
        counts_by_cid = {cid: (0, 0, 0) for cid in class_names}

    per_class: list[ClassMetrics] = []
    pothole_metrics: ClassMetrics | None = None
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

        cls_entry = ClassMetrics(
            class_id=cid,
            class_name=cname,
            precision=round(float(p_c), 4),
            recall=round(float(r_c), 4),
            ap50=round(float(ap50_c), 4),
            ap50_95=round(float(ap_c), 4),
            tp=tp,
            fp=fp,
            fn=fn,
        )
        per_class.append(cls_entry)
        if cname.strip().lower() == "pothole":
            pothole_metrics = cls_entry

    save_dir_raw = getattr(metrics, "save_dir", None)
    save_dir = Path(save_dir_raw) if save_dir_raw is not None else None

    return EvaluationResult(
        weights_path=str(weights_path),
        data_yaml_path=str(data_yaml_path),
        split=split,
        device=resolved_device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        precision=round(float(box.mp), 4),
        recall=round(float(box.mr), 4),
        map50=round(float(box.map50), 4),
        map50_95=round(float(box.map), 4),
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
        per_class=tuple(per_class),
        pothole=pothole_metrics,
        confusion_matrix_path=_find_plot_file(
            save_dir, ("confusion_matrix.png", "confusion_matrix_normalized.png")
        ),
        pr_curve_path=_find_plot_file(save_dir, ("BoxPR_curve.png", "PR_curve.png")),
    )


def evaluate_labeled_dataset(
    weights_path: Path | str,
    data_yaml_path: Path | str,
    *,
    split: str = "val",
    imgsz: int | None = None,
    conf: float = 0.25,
    iou: float | None = None,
    device: str = "auto",
    output_dir: Path | str | None = None,
    model_loader: Callable[[Path], Any] | None = None,
) -> EvaluationResult:
    """Evaluate YOLO weights on a verified labeled split and save plots if requested."""
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights}")

    yaml_path = Path(data_yaml_path).resolve()
    _ensure_labeled_split(yaml_path, split)

    defaults = PipelineConfig()
    effective_imgsz = imgsz or defaults.imgsz
    effective_iou = iou if iou is not None else defaults.iou_threshold
    resolved_dev = resolve_device(device)

    loader = model_loader or _default_yolo_loader
    model = loader(weights)
    return _run_single_val(
        model,
        weights_path=weights,
        data_yaml_path=yaml_path,
        split=split,
        imgsz=effective_imgsz,
        conf=conf,
        iou=effective_iou,
        resolved_device=resolved_dev,
        plots=True,
        output_dir=Path(output_dir) if output_dir is not None else None,
    )


def run_confidence_sweep(
    weights_path: Path | str,
    data_yaml_path: Path | str,
    *,
    thresholds: tuple[float, ...] = DEFAULT_CONF_THRESHOLDS,
    split: str = "val",
    imgsz: int | None = None,
    iou: float | None = None,
    device: str = "auto",
    model_loader: Callable[[Path], Any] | None = None,
) -> ConfidenceSweepReport:
    """Evaluate precision, recall, FP/FN, and pothole metrics across confidence thresholds."""
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights}")

    yaml_path = Path(data_yaml_path).resolve()
    _ensure_labeled_split(yaml_path, split)

    defaults = PipelineConfig()
    effective_imgsz = imgsz or defaults.imgsz
    effective_iou = iou if iou is not None else defaults.iou_threshold
    resolved_dev = resolve_device(device)

    loader = model_loader or _default_yolo_loader
    model = loader(weights)

    points: list[ThresholdSweepPoint] = []
    for threshold in thresholds:
        res = _run_single_val(
            model,
            weights_path=weights,
            data_yaml_path=yaml_path,
            split=split,
            imgsz=effective_imgsz,
            conf=float(threshold),
            iou=effective_iou,
            resolved_device=resolved_dev,
            plots=False,
            output_dir=None,
        )
        points.append(
            ThresholdSweepPoint(
                conf=float(threshold),
                iou=effective_iou,
                precision=res.precision,
                recall=res.recall,
                map50=res.map50,
                tp=res.total_tp,
                fp=res.total_fp,
                fn=res.total_fn,
                pothole_precision=res.pothole.precision if res.pothole else None,
                pothole_recall=res.pothole.recall if res.pothole else None,
                pothole_fp=res.pothole.fp if res.pothole else None,
                pothole_fn=res.pothole.fn if res.pothole else None,
            )
        )

    return ConfidenceSweepReport(
        data_yaml_path=str(yaml_path),
        split=split,
        imgsz=effective_imgsz,
        iou=effective_iou,
        points=tuple(points),
    )
