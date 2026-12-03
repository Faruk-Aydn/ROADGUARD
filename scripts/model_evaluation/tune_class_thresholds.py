"""Per-class confidence threshold tuning on the validation split (never internal_test).

Runs the model once at a low confidence, greedily matches predictions to ground truth per
class (IoU >= 0.5), then sweeps the threshold per class and reports the F1-optimal value
together with precision/recall at that point. Output feeds `min_confidence` in fusion configs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def match_image(
    preds: list[tuple[int, float, np.ndarray]],
    gts: list[tuple[int, np.ndarray]],
    *,
    iou_threshold: float = 0.5,
) -> list[tuple[int, float, bool]]:
    """Greedy, confidence-ordered matching. Returns (class, confidence, is_true_positive)."""
    used: set[int] = set()
    out: list[tuple[int, float, bool]] = []
    for cls, conf, box in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = -1, iou_threshold
        for idx, (g_cls, g_box) in enumerate(gts):
            if idx in used or g_cls != cls:
                continue
            value = iou(box, g_box)
            if value >= best_iou:
                best, best_iou = idx, value
        if best >= 0:
            used.add(best)
        out.append((cls, conf, best >= 0))
    return out


def sweep(
    matches: list[tuple[float, bool]], total_gt: int, thresholds: np.ndarray
) -> list[dict[str, float]]:
    rows = []
    confs = np.array([m[0] for m in matches]) if matches else np.zeros(0)
    tps = (
        np.array([m[1] for m in matches], dtype=bool)
        if matches
        else np.zeros(0, dtype=bool)
    )
    for t in thresholds:
        keep = confs >= t
        tp = int((tps & keep).sum())
        fp = int((~tps & keep).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_gt if total_gt else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        rows.append(
            {
                "threshold": round(float(t), 3),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
            }
        )
    return rows


def _read_gt(label_path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if not label_path.is_file():
        return out
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        out.append(
            (
                cls,
                np.array(
                    [
                        (cx - w / 2) * width,
                        (cy - h / 2) * height,
                        (cx + w / 2) * width,
                        (cy + h / 2) * height,
                    ]
                ),
            )
        )
    return out


def tune(
    weights: Path,
    dataset_root: Path,
    *,
    split: str = "val",
    imgsz: int = 640,
    device: str = "0",
    min_conf: float = 0.05,
) -> dict[str, Any]:
    if split != "val":
        raise ValueError("Threshold tuning is only allowed on the val split.")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    if not any(p.suffix.lower() in IMAGE_EXTENSIONS for p in img_dir.iterdir()):
        raise FileNotFoundError(f"No images found in {img_dir}")

    per_class: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    gt_count: dict[int, int] = defaultdict(int)
    for result in model.predict(
        source=str(img_dir),  # stream from disk; a path list is loaded into RAM at once
        conf=min_conf,
        iou=0.45,
        imgsz=imgsz,
        device=device,
        stream=True,
        verbose=False,
    ):
        img_path = Path(result.path)
        height, width = result.orig_shape
        gts = _read_gt(lbl_dir / f"{img_path.stem}.txt", width, height)
        for cls, _ in gts:
            gt_count[cls] += 1
        boxes = result.boxes
        preds = [
            (int(c), float(s), np.array(b))
            for c, s, b in zip(
                boxes.cls.tolist(),
                boxes.conf.tolist(),
                boxes.xyxy.tolist(),
                strict=True,
            )
        ]
        for cls, conf, ok in match_image(preds, gts):
            per_class[cls].append((conf, ok))

    thresholds = np.round(np.arange(min_conf, 0.951, 0.025), 3)
    classes = {}
    for cid, name in names.items():
        rows = sweep(per_class[cid], gt_count[cid], thresholds)
        best = max(rows, key=lambda r: (r["f1"], r["recall"]))
        at_035 = (
            next(r for r in rows if abs(r["threshold"] - 0.35) < 1e-6)
            if any(abs(r["threshold"] - 0.35) < 1e-6 for r in rows)
            else None
        )
        classes[name] = {
            "gt_boxes": gt_count[cid],
            "best": best,
            "at_0.35": at_035,
            "curve": rows,
        }
    return {
        "weights": str(weights),
        "dataset_root": str(dataset_root),
        "split": split,
        "imgsz": imgsz,
        "iou_match": 0.5,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "classes": classes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("C:/RoadGuardData/RDD2022/prepared/rdd2022_yolo"),
    )
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = tune(
            args.weights,
            args.dataset_root,
            split=args.split,
            imgsz=args.imgsz,
            device=args.device,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, data in report["classes"].items():
        b = data["best"]
        print(
            f"{name}: best t={b['threshold']} P={b['precision']} R={b['recall']} F1={b['f1']} "
            f"(gt={data['gt_boxes']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
