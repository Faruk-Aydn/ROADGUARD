"""Derive a single-class pothole (D40) dataset from the prepared RDD2022 YOLO dataset.

- train: every image containing a pothole + a seeded sample of hard negatives
  (crack-only and damage-free images) so the model learns "crack != pothole".
- val / internal_test: the full splits, unchanged image sets, pothole labels only, so
  pothole AP stays directly comparable with the 4-class models on the same images.
Images are hard-linked (same volume) or copied; the source dataset is never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

SOURCE_POTHOLE_CLASS = 3
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SOURCE = Path("C:/RoadGuardData/RDD2022/prepared/rdd2022_yolo")
DEFAULT_OUTPUT = Path("C:/RoadGuardData/RDD2022/prepared/pothole_specialist")


def pothole_lines(label_path: Path) -> list[str]:
    """Return label lines for the pothole class re-indexed to 0."""
    if not label_path.is_file():
        return []
    out: list[str] = []
    for raw in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split()
        if (
            len(parts) == 5
            and parts[0].isdigit()
            and int(parts[0]) == SOURCE_POTHOLE_CLASS
        ):
            out.append(" ".join(["0", *parts[1:]]))
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_split(
    source_root: Path,
    output_root: Path,
    split: str,
    *,
    negative_ratio: float | None,
    rng: random.Random,
) -> dict[str, Any]:
    img_dir = source_root / "images" / split
    lbl_dir = source_root / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {img_dir}")
    images = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    positives: list[tuple[Path, list[str]]] = []
    negatives: list[Path] = []
    for img in images:
        lines = pothole_lines(lbl_dir / f"{img.stem}.txt")
        (positives.append((img, lines)) if lines else negatives.append(img))

    if negative_ratio is None:
        kept_negatives = negatives
    else:
        count = min(len(negatives), round(len(positives) * negative_ratio))
        kept_negatives = sorted(rng.sample(negatives, count))

    out_img = output_root / "images" / split
    out_lbl = output_root / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    boxes = 0
    for img, lines in positives:
        _link_or_copy(img, out_img / img.name)
        (out_lbl / f"{img.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        boxes += len(lines)
    for img in kept_negatives:
        _link_or_copy(img, out_img / img.name)
        (out_lbl / f"{img.stem}.txt").write_text("", encoding="utf-8")

    return {
        "split": split,
        "source_images": len(images),
        "pothole_images": len(positives),
        "pothole_boxes": boxes,
        "negative_images": len(kept_negatives),
        "total_images": len(positives) + len(kept_negatives),
    }


def build(
    source_root: Path,
    output_root: Path,
    *,
    negative_ratio: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if output_root == source_root or output_root.is_relative_to(source_root):
        raise ValueError("Output must not be inside the source dataset.")
    rng = random.Random(seed)
    splits = {
        "train": build_split(
            source_root, output_root, "train", negative_ratio=negative_ratio, rng=rng
        ),
        "val": build_split(
            source_root, output_root, "val", negative_ratio=None, rng=rng
        ),
    }
    if (source_root / "images" / "internal_test").is_dir():
        splits["internal_test"] = build_split(
            source_root, output_root, "internal_test", negative_ratio=None, rng=rng
        )

    data_yaml: dict[str, Any] = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pothole"},
    }
    if "internal_test" in splits:
        data_yaml["test"] = "images/internal_test"
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), "utf-8"
    )

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": str(source_root),
        "output": str(output_root),
        "negative_ratio": negative_ratio,
        "seed": seed,
        "splits": splits,
    }
    (output_root / "build_report.json").write_text(
        json.dumps(report, indent=2), "utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        report = build(
            args.source, args.output, negative_ratio=args.negative_ratio, seed=args.seed
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
