"""Build non-destructive oversampled train manifests for RoadGuard E2 experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scripts.training.train_rdd2022 import (
    _IMAGE_EXTENSIONS,
    validate_dataset_and_splits,
)

DEFAULT_DATASET_YAML = Path("C:/RoadGuardData/RDD2022/prepared/rdd2022_yolo/data.yaml")
DEFAULT_E2_MANIFEST = Path(
    "C:/RoadGuardData/RDD2022/prepared/a6_4_manifests/e2_train_2x_pothole.txt"
)


def _image_contains_class(label_path: Path, target_class_id: int) -> bool:
    if not label_path.is_file():
        return False
    for raw_line in label_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        try:
            if int(parts[0]) == target_class_id:
                return True
        except ValueError:
            continue
    return False


def build_pothole_oversampled_manifest(
    dataset_yaml_path: Path,
    output_manifest_path: Path,
    *,
    target_class_id: int = 3,
    repeat_factor: int = 2,
) -> dict[str, Any]:
    """Generate a train-only manifest repeating images that contain `target_class_id`."""
    if repeat_factor < 1:
        raise ValueError(f"'repeat_factor' must be >= 1, got {repeat_factor}.")
    if target_class_id < 0:
        raise ValueError(f"'target_class_id' must be >= 0, got {target_class_id}.")

    info = validate_dataset_and_splits(
        dataset_yaml_path.resolve(),
        train_split="train",
        val_split="val",
    )
    dataset_root: Path = info["dataset_root"]
    train_dir: Path = info["train_path"]
    if not train_dir.is_dir():
        raise NotADirectoryError(
            f"Expected directory for train split, got: {train_dir}"
        )

    labels_dir = (dataset_root / "labels" / train_dir.name).resolve()
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Train labels directory not found: {labels_dir}")

    train_images = sorted(
        p.resolve()
        for p in train_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not train_images:
        raise ValueError(f"No train images found under: {train_dir}")

    lines: list[str] = []
    target_images = 0
    for img_path in train_images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing label `.txt` for train image: {lbl_path}")
        has_target = _image_contains_class(lbl_path, target_class_id)
        copies = repeat_factor if has_target else 1
        if has_target:
            target_images += 1
        lines.extend([str(img_path)] * copies)

    out_resolved = output_manifest_path.resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    out_resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "dataset_yaml": str(dataset_yaml_path.resolve()),
        "output_manifest": str(out_resolved),
        "target_class_id": target_class_id,
        "repeat_factor": repeat_factor,
        "train_unique_images": len(train_images),
        "target_class_images": target_images,
        "total_entries": len(lines),
        "duplicate_entries": len(lines) - len(train_images),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the E2 oversampled train manifest."""
    parser = argparse.ArgumentParser(
        description="Build non-destructive pothole-oversampled train manifest for E2."
    )
    parser.add_argument("--dataset-yaml", type=Path, default=DEFAULT_DATASET_YAML)
    parser.add_argument("--output", type=Path, default=DEFAULT_E2_MANIFEST)
    parser.add_argument("--target-class-id", type=int, default=3)
    parser.add_argument("--repeat-factor", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    try:
        stats = build_pothole_oversampled_manifest(
            args.dataset_yaml,
            args.output,
            target_class_id=args.target_class_id,
            repeat_factor=args.repeat_factor,
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0
    except (
        ValueError,
        TypeError,
        FileNotFoundError,
        NotADirectoryError,
        KeyError,
        OSError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
