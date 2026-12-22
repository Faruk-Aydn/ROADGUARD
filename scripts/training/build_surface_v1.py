"""Build a road-surface classification set for the crack surface gate (default: surface_v2).

Source: StreetSurfaceVis v1.0 (Mapillary street-level images, CC BY-SA 4.0), 1024x576 like the
16:9 phone mount. Every image is cropped with roadguard_vision.surface.crop_surface_band (the
same crop the live gate uses) and stored in the Ultralytics classification layout:

    <output>/train/<class>/*.jpg   (StreetSurfaceVis train=True)
    <output>/val/<class>/*.jpg     (StreetSurfaceVis train=False, the dataset's own test split)
    <output>/field_test/<class>/*.jpg  (optional: labelled RoadGuard field frames, evaluation only)

Classes: asphalt (asphalt + concrete: what the RDD2022 crack model is trained on),
paving (paving_stones + sett), unpaved.

Synthetic bonnets (--hood-copies): a phone on a windscreen holder sees the vehicle's bonnet in
the lower part of the road band, and how much of it depends on how the holder tilts (session 55:
from ~10% to over half of the band). StreetSurfaceVis has no bonnets, so a classifier trained on
it calls a mostly-bonnet crop "asphalt" (dark, smooth). Each train image therefore also gets
seeded copies with a dark, curved, slightly reflective bonnet over a random lower fraction.
Validation and field-test images are never augmented.

Extra train sources (--extra-train CLASS=GLOB[@LIMIT][*REPEAT]) add real vehicle-camera frames,
e.g. the training block of a field drive (paving, with the real bonnet) together with dashcam
asphalt from another dataset, so the bonnet itself cannot become a cue for either class.
Only field rows whose `split` is in --field-test-splits go to field_test (default: eval), so a
field block used for training is never scored.
Caution, measured: paving frames of the deployment vehicle teach its bonnet as a paving cue.
surface_v3 (session-55 paving x4 + Bucko asphalt) reached 64/69 field paving but called 22 of 71
held-out field asphalt frames paving; surface_v2 (no field frames) kept asphalt at 71/71 and is
the one deployed. Always score held-out asphalt from the same vehicle before using such a set.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from roadguard_vision.surface import DEFAULT_INPUT_SIZE, SurfaceBand, crop_surface_band

DEFAULT_SSV_CSV = Path(
    "C:/RoadGuardData/external/streetsurfacevis/download/streetSurfaceVis_v1_0.csv"
)
DEFAULT_SSV_IMAGES = Path("C:/RoadGuardData/external/streetsurfacevis/extracted/s_1024")
DEFAULT_OUTPUT = Path("C:/RoadGuardData/prepared/surface_v2")

SSV_CLASS = {
    "asphalt": "asphalt",
    "concrete": "asphalt",
    "paving_stones": "paving",
    "sett": "paving",
    "unpaved": "unpaved",
}
FIELD_CLASS = {
    "asfalt": "asphalt",
    "parke": "paving",
}  # 'karisik'/'gecersiz' are skipped
JPEG_QUALITY = 95


def ssv_items(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    """(split, class, mapillary id) for every row with a known surface type."""
    items = []
    for r in rows:
        cls = SSV_CLASS.get(r.get("surface_type", ""))
        if cls is None:
            continue
        mid = r["mapillary_image_id"]
        if not re.fullmatch(r"[0-9]{1,32}", mid):
            raise ValueError(
                f"Non-numeric Mapillary id in StreetSurfaceVis CSV: {mid[:40]!r}"
            )
        split = "train" if r.get("train", "").strip().lower() == "true" else "val"
        items.append((split, cls, mid))
    return items


@dataclass(frozen=True, slots=True)
class ExtraSource:
    cls: str
    pattern: str
    limit: int | None = None
    repeat: int = 1


_EXTRA_RE = re.compile(r"^(asphalt|paving|unpaved)=(.+?)(?:@(\d+))?(?:\*(\d+))?$")


def parse_extra(spec: str) -> ExtraSource:
    """Parse CLASS=GLOB[@LIMIT][*REPEAT], e.g. 'paving=C:/f/train_negatives/*.jpg*4'."""
    match = _EXTRA_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f"Bad --extra-train spec (CLASS=GLOB[@LIMIT][*REPEAT]): {spec!r}"
        )
    cls, pattern, limit, repeat = match.groups()
    return ExtraSource(
        cls,
        pattern,
        int(limit) if limit else None,
        max(1, int(repeat)) if repeat else 1,
    )


def extra_files(source: ExtraSource, seed: int) -> list[Path]:
    """Sorted matches of the glob, a seeded sample of at most `limit` when given."""
    files = sorted(Path(f) for f in glob.glob(source.pattern) if Path(f).is_file())
    if source.limit is not None and len(files) > source.limit:
        picked = np.random.default_rng(seed).choice(
            len(files), source.limit, replace=False
        )
        files = [files[i] for i in sorted(picked)]
    return files


def field_items(
    labels_csv: Path, splits: frozenset[str] | None = None
) -> list[tuple[str, str]]:
    """(class, frame file name) for field frames labelled asphalt or paving.

    `splits` keeps only rows whose `split` column is one of them (None keeps all rows).
    """
    with labels_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        cls = FIELD_CLASS.get(r.get("surface", ""))
        name = r.get("frame_file", "")
        if cls is None or (splits is not None and r.get("split", "") not in splits):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) or ".." in name:
            raise ValueError(
                f"Unexpected frame file name in {labels_csv}: {name[:40]!r}"
            )
        out.append((cls, name))
    return out


def add_synthetic_hood(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cover a random lower part of a BGR crop with a dark, curved, faintly reflective bonnet."""
    h, w = crop.shape[:2]
    fraction = rng.uniform(0.12, 0.6)
    bulge = rng.uniform(0.0, 0.18) * h  # bonnet edge is higher in the middle
    tilt = rng.uniform(-0.08, 0.08) * h  # holder roll
    xs = np.linspace(-1.0, 1.0, w)
    edge = h * (1.0 - fraction) - bulge * (1.0 - xs**2) + tilt * xs
    rows = np.arange(h)[:, None]
    mask = rows >= edge[None, :]

    base = rng.uniform(8, 70)
    tint = rng.uniform(-12, 12, size=3)
    shade = np.clip(base + tint, 0, 255)
    gradient = np.linspace(1.0, rng.uniform(0.5, 0.9), h)[:, None, None]
    hood = np.broadcast_to(shade, (h, w, 3)) * gradient

    # The bonnet mirrors the scene above it (blurred, weak), as on a real painted bonnet.
    reflection = cv2.GaussianBlur(np.ascontiguousarray(crop[::-1]), (0, 0), sigmaX=6)
    hood = hood + rng.uniform(0.05, 0.3) * reflection.astype(np.float32)
    out = crop.astype(np.float32)
    out[mask] = np.clip(hood, 0, 255)[mask]
    return out.astype(np.uint8)


def _read_crop(src: Path, band: SurfaceBand, size: int) -> np.ndarray | None:
    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return crop_surface_band(image, band, size)


def _write(dst: Path, crop: np.ndarray) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))


def build(
    *,
    ssv_csv: Path,
    ssv_images: Path,
    output: Path,
    field_frames: Path | None = None,
    size: int = DEFAULT_INPUT_SIZE,
    hood_copies: int = 1,
    seed: int = 42,
    extra_train: list[ExtraSource] | None = None,
    field_test_splits: frozenset[str] | None = frozenset({"eval"}),
) -> dict[str, object]:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    band = SurfaceBand()
    with ssv_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    rng = np.random.default_rng(seed)
    counts: Counter[str] = Counter()
    missing = 0
    for split, cls, mid in ssv_items(rows):
        src = ssv_images / f"{mid}.jpg"
        crop = _read_crop(src, band, size) if src.is_file() else None
        if crop is None or not _write(output / split / cls / f"ssv_{mid}.jpg", crop):
            missing += 1
            continue
        counts[f"{split}/{cls}"] += 1
        if split != "train":
            continue
        for k in range(hood_copies):
            hooded = add_synthetic_hood(crop, rng)
            if _write(output / split / cls / f"ssv_{mid}_hood{k}.jpg", hooded):
                counts[f"{split}/{cls}/hood"] += 1

    for index, source in enumerate(extra_train or []):
        files = extra_files(source, seed + index)
        if not files:
            raise FileNotFoundError(f"--extra-train matched no files: {source.pattern}")
        for src in files:
            crop = _read_crop(src, band, size)
            if crop is None:
                missing += 1
                continue
            tag = re.sub(r"[^A-Za-z0-9_-]", "_", f"{src.parent.name}_{src.stem}")[:100]
            for k in range(source.repeat):
                if _write(
                    output / "train" / source.cls / f"extra{index}_{tag}_r{k}.jpg", crop
                ):
                    counts[f"train/{source.cls}/extra{index}"] += 1

    if field_frames is not None:
        for cls, name in field_items(field_frames / "labels.csv", field_test_splits):
            crop = _read_crop(field_frames / "frames" / name, band, size)
            if crop is not None and _write(
                output / "field_test" / cls / f"field_{name}", crop
            ):
                counts[f"field_test/{cls}"] += 1
            else:
                missing += 1

    report = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "band": band.model_dump(),
        "input_size": size,
        "hood_copies_per_train_image": hood_copies,
        "seed": seed,
        "extra_train": [asdict(source) for source in (extra_train or [])],
        "field_test_splits": sorted(field_test_splits) if field_test_splits else None,
        "class_map": SSV_CLASS,
        "counts": dict(sorted(counts.items())),
        "missing_or_unreadable": missing,
        "sources": {
            "streetsurfacevis": "StreetSurfaceVis v1.0, CC BY-SA 4.0 (Kapp et al., 2025)",
            "field": str(field_frames) if field_frames else None,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "build_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the road-surface classification set."
    )
    parser.add_argument("--ssv-csv", type=Path, default=DEFAULT_SSV_CSV)
    parser.add_argument("--ssv-images", type=Path, default=DEFAULT_SSV_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--field-frames",
        type=Path,
        default=None,
        help="Field set folder with labels.csv and frames/ (evaluation split only).",
    )
    parser.add_argument("--size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--hood-copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--extra-train",
        action="append",
        default=[],
        help="CLASS=GLOB[@LIMIT][*REPEAT]; repeatable. Real camera frames, not augmented.",
    )
    parser.add_argument(
        "--field-test-splits",
        default="eval",
        help="Comma-separated `split` values of field rows to score (default: eval).",
    )
    args = parser.parse_args(argv)
    report = build(
        ssv_csv=args.ssv_csv,
        ssv_images=args.ssv_images,
        output=args.output,
        field_frames=args.field_frames,
        size=args.size,
        hood_copies=args.hood_copies,
        seed=args.seed,
        extra_train=[parse_extra(spec) for spec in args.extra_train],
        field_test_splits=frozenset(x for x in args.field_test_splits.split(",") if x),
    )
    print(json.dumps(report["counts"], indent=2))
    print(f"missing_or_unreadable: {report['missing_or_unreadable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
