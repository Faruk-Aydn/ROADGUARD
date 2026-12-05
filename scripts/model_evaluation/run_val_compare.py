"""Evaluate a candidate checkpoint with the exact A6.3 `model.val()` protocol.

Runs the standard (conf=0.001) and production (conf=0.35) regimes on the `val` split and
writes a JSON summary next to the experiment reports. `internal_test` is refused unless
`--final` is passed explicitly (it is reserved for the single final model check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.model_evaluation.run_baseline_a63 import (
    run_val_evaluation,
    write_resolved_eval_yaml,
)

DEFAULT_DATA_YAML = Path("C:/RoadGuardData/RDD2022/prepared/rdd2022_yolo/data.yaml")
REGIMES = (("standard", 0.001), ("production", 0.35))


def resolve_split(split: str, *, final: bool) -> str:
    """Map a user split name to the dataset split, guarding the held-out test set."""
    normalized = split.strip().lower()
    if normalized in {"val", "validation"}:
        return "val"
    if normalized in {"internal_test", "test"}:
        if not final:
            raise ValueError(
                "internal_test is reserved for the final selected model; pass --final to use it."
            )
        return "test"
    raise ValueError(f"Unsupported split: {split!r}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(
    weights: Path,
    *,
    label: str,
    data_yaml: Path,
    split: str,
    work_dir: Path,
    device: str = "0",
    imgsz: int = 640,
    iou: float = 0.45,
    batch: int = 8,
    workers: int = 2,
) -> dict[str, Any]:
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    resolved_yaml = write_resolved_eval_yaml(data_yaml, work_dir)
    model = YOLO(str(weights))
    results: dict[str, Any] = {
        "label": label,
        "weights": str(weights),
        "weights_sha256": sha256_of(weights),
        "split": split,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": {"imgsz": imgsz, "iou": iou, "batch": batch},
        "regimes": {},
    }
    for regime, conf in REGIMES:
        results["regimes"][regime] = run_val_evaluation(
            model,
            data_yaml_path=resolved_yaml,
            split=split,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            batch=batch,
            workers=workers,
            device=device,
            work_dir=work_dir,
            run_name=f"{label}_{split}_{regime}",
            copy_plots_prefix=None,
            reports_dir=work_dir,
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON output path")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--split", default="val")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("C:/RoadGuardData/runs/eval")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        split = resolve_split(args.split, final=args.final)
        result = evaluate(
            args.weights,
            label=args.label,
            data_yaml=args.data,
            split=split,
            work_dir=args.work_dir / args.label,
            device=args.device,
            imgsz=args.imgsz,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for regime, data in result["regimes"].items():
        per_class = ", ".join(
            f"{c['class_name']}={c['ap50']}" for c in data["per_class"]
        )
        print(
            f"[{regime}] P={data['precision']} R={data['recall']} mAP50={data['map50']} "
            f"mAP50-95={data['map50_95']} | AP50: {per_class}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
