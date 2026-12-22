"""Build the pothole v3 dataset: RDD2022 D40 (P1 set) + Slovak dashcam potholes + paving negatives.

Why: the P1 specialist misses small, distant potholes on live dashcam footage and the crack model
fires on interlocking paving stones. v3 adds
- Bučko et al. dashcam potholes (Slovakia, 1920x1080, YOLO labels; figshare 21214400 v3). The
  dataset holds 7 videos; splits are by video so no near-identical frame crosses a split.
  Class 1 (manhole) labels are dropped, so manholes become background ("manhole != pothole").
- StreetSurfaceVis paving_stones / sett images in good condition as empty-label negatives
  (Zenodo 11449977, CC BY-SA 4.0). Images rated "bad" are skipped: they may show potholes.
- Optional field negatives: frames from our own drives with no pothole (paving), empty labels.

Splits written:
- train: P1 train + Bučko train videos + negatives
- val: the RDD2022 val split, pothole labels only (unchanged from P1, so AP stays comparable)
- val_bucko: Bučko Clear_weather Vid_2 (model selection on dashcam footage)
- test_bucko: Bučko Sunset video (held out; measured once at the end)

Sources are never modified; images are hard-linked when possible, otherwise copied.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

DEFAULT_P1 = Path("C:/RoadGuardData/RDD2022/prepared/pothole_specialist")
DEFAULT_BUCKO = Path(
    "C:/RoadGuardData/external/bucko_potholes/extracted/Potholes_dataset"
)
DEFAULT_SSV_CSV = Path(
    "C:/RoadGuardData/external/streetsurfacevis/download/streetSurfaceVis_v1_0.csv"
)
DEFAULT_SSV_IMAGES = Path("C:/RoadGuardData/external/streetsurfacevis/extracted/s_1024")
DEFAULT_OUTPUT = Path("C:/RoadGuardData/prepared/pothole_v3")

BUCKO_POTHOLE_CLASS = 0
# (folder, video id or None for folders that hold a single video) -> split
BUCKO_VAL = {("Clear_weather", "Vid_2")}
BUCKO_TEST = {("Sunset", None)}
SSV_NEGATIVE = {
    ("paving_stones", "excellent"),
    ("paving_stones", "good"),
    ("sett", "good"),
    ("sett", "intermediate"),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_VIDEO_RE = re.compile(r"^(Vid_\d+)_")


def bucko_video_key(folder: str, filename: str) -> tuple[str, str | None]:
    """Video identity of a Bučko frame: folders other than Clear_weather hold one video each."""
    match = _VIDEO_RE.match(filename)
    if folder == "Clear_weather" and match:
        return folder, match.group(1)
    return folder, None


def bucko_split(key: tuple[str, str | None]) -> str:
    if key in BUCKO_VAL:
        return "val_bucko"
    if key in BUCKO_TEST:
        return "test_bucko"
    return "train"


def pothole_only(label_text: str, keep_class: int = BUCKO_POTHOLE_CLASS) -> list[str]:
    """Keep the pothole class re-indexed to 0; drop every other class (manholes)."""
    out: list[str] = []
    for raw in label_text.splitlines():
        parts = raw.split()
        if len(parts) == 5 and parts[0].isdigit() and int(parts[0]) == keep_class:
            out.append(" ".join(["0", *parts[1:]]))
    return out


def select_ssv_negatives(
    rows: list[dict[str, str]], limit: int, seed: int
) -> list[str]:
    """Mapillary ids of paving/sett images in good condition, a seeded sample of at most `limit`.

    The CSV is downloaded data and its ids become file names, so only plain digits are accepted.
    """
    ids = sorted(
        r["mapillary_image_id"]
        for r in rows
        if (r.get("surface_type"), r.get("surface_quality")) in SSV_NEGATIVE
    )
    bad = [i for i in ids if not re.fullmatch(r"[0-9]{1,32}", i)]
    if bad:
        raise ValueError(
            f"Non-numeric Mapillary ids in StreetSurfaceVis CSV: {bad[:3]}"
        )
    random.Random(seed).shuffle(ids)
    return sorted(ids[:limit])


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _put(out: Path, split: str, name: str, image: Path, label_lines: list[str]) -> None:
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    _link_or_copy(image, img_dir / f"{name}{image.suffix.lower()}")
    (lbl_dir / f"{name}.txt").write_text(
        "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
    )


def _find_image(folder: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
        p = folder / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def build(
    *,
    p1_root: Path,
    bucko_root: Path,
    ssv_csv: Path | None,
    ssv_images: Path | None,
    field_negatives: Path | None,
    output: Path,
    ssv_limit: int,
    seed: int,
) -> dict[str, Any]:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output {output} is not empty; choose a new folder.")
    counts: dict[str, dict[str, int]] = {}

    def bump(split: str, key: str, n: int = 1) -> None:
        counts.setdefault(split, {}).setdefault(key, 0)
        counts[split][key] += n

    # 1) P1 (RDD2022 D40) train and val, unchanged.
    for split in ("train", "val"):
        for img in sorted((p1_root / "images" / split).iterdir()):
            if img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl = p1_root / "labels" / split / f"{img.stem}.txt"
            lines = (
                lbl.read_text(encoding="utf-8").splitlines() if lbl.is_file() else []
            )
            lines = [l for l in lines if l.strip()]
            _put(output, split, f"rdd_{img.stem}", img, lines)
            bump(split, "rdd_images")
            bump(split, "rdd_boxes", len(lines))

    # 2) Bučko dashcam potholes, split by video.
    for folder in sorted(p for p in bucko_root.iterdir() if p.is_dir()):
        for lbl in sorted(folder.glob("*.txt")):
            img = _find_image(folder, lbl.stem)
            if img is None:
                continue
            split = bucko_split(bucko_video_key(folder.name, lbl.stem))
            lines = pothole_only(lbl.read_text(encoding="utf-8", errors="replace"))
            _put(output, split, f"bucko_{folder.name}_{lbl.stem}", img, lines)
            bump(split, "bucko_images")
            bump(split, "bucko_boxes", len(lines))

    # 3) StreetSurfaceVis paving negatives (train only).
    if ssv_csv and ssv_images and ssv_csv.is_file() and ssv_images.is_dir():
        with ssv_csv.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for mid in select_ssv_negatives(rows, ssv_limit, seed):
            img = _find_image(ssv_images, mid)
            if img is None:
                bump("train", "ssv_missing")
                continue
            _put(output, "train", f"ssv_{mid}", img, [])
            bump("train", "ssv_negatives")

    # 4) Own-drive negatives (train only).
    if field_negatives and field_negatives.is_dir():
        for img in sorted(field_negatives.iterdir()):
            if img.suffix.lower() in IMAGE_EXTENSIONS:
                _put(output, "train", f"field_{img.stem}", img, [])
                bump("train", "field_negatives")

    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(output).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "pothole"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (output / "data_bucko.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(output).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val_bucko",
                "test": "images/test_bucko",
                "names": {0: "pothole"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    report = {
        "created_utc": datetime.now(UTC).isoformat(),
        "sources": {
            "p1": str(p1_root),
            "bucko": str(bucko_root),
            "ssv_csv": str(ssv_csv) if ssv_csv else None,
            "ssv_images": str(ssv_images) if ssv_images else None,
            "field_negatives": str(field_negatives) if field_negatives else None,
        },
        "bucko_split": {
            "val_bucko": sorted(map(str, BUCKO_VAL)),
            "test_bucko": sorted(map(str, BUCKO_TEST)),
        },
        "ssv_limit": ssv_limit,
        "seed": seed,
        "counts": counts,
    }
    (output / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the pothole v3 dataset.")
    ap.add_argument("--p1", type=Path, default=DEFAULT_P1)
    ap.add_argument("--bucko", type=Path, default=DEFAULT_BUCKO)
    ap.add_argument("--ssv-csv", type=Path, default=DEFAULT_SSV_CSV)
    ap.add_argument("--ssv-images", type=Path, default=DEFAULT_SSV_IMAGES)
    ap.add_argument("--field-negatives", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--ssv-limit", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    try:
        report = build(
            p1_root=args.p1,
            bucko_root=args.bucko,
            ssv_csv=args.ssv_csv,
            ssv_images=args.ssv_images,
            field_negatives=args.field_negatives,
            output=args.output,
            ssv_limit=args.ssv_limit,
            seed=args.seed,
        )
    except (FileExistsError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
