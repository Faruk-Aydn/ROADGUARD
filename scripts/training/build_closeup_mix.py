"""Build the close-up pothole dataset and the RDD + close-up training mix (P2).

Why: RDD2022 potholes are mostly small and distant (vehicle cameras). Close-up / handheld
photos of large potholes are rare there, and P1 misses them. Two CC BY 4.0 Roboflow exports
(downloaded from Hugging Face) add that view:

  * Ryukijano/Pothole-detection-Yolov8  (YOLO txt)   - roboflow project-ssayl/potholes-detection
  * keremberke/pothole-segmentation     (COCO json)  - roboflow imacs-pothole-detection

Roboflow stores flipped copies of one source photo as `<name>_jpg.rf.<hash>.jpg`; splits are
made per source photo (dataset + name) so no copy of a test photo is ever trained on.
Split: 70 % train / 10 % val (threshold tuning) / 20 % test (final check, used once).

v2 (default, used for P3): the full project-ssayl export (Roboflow API, ~4.6k source
photos instead of the 100-per-split HF mirror), one image per source photo (YOLO applies
its own flips), and images that match RDD val / internal_test by perceptual hash (dHash,
Hamming <= 4) are dropped so RDD evaluation stays clean. Rejected exports and why:
itesm-9ya0h/pothole-detection-lsz3t (contains RDD2022 frames -> eval leakage),
tana-kandjembe/road-pothole-detection-iyzjp (dashcam, RDD overlap risk, not close-up),
yeeun-kim-fyvoj/pothole-vhmow (wrong labels, e.g. text banners boxed as potholes).
v1 (P2, commit 80cae39): HF mirrors only, all augmented copies, close-up train x4.

Output (C:/RoadGuardData/prepared/pothole_closeup_v2):
  images|labels/{train,val,test}     close-up only
  mix_train/images|labels            RDD pothole_specialist train + close-up train x REPEAT
  data_mix.yaml                      train: mix_train, val: RDD val + close-up val
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

RAW = Path("C:/RoadGuardData/external/pothole_closeup/raw")
RDD = Path("C:/RoadGuardData/RDD2022/prepared/pothole_specialist")
OUT = Path("C:/RoadGuardData/prepared/pothole_closeup_v2")
REPEAT = 1
SSAYL_FULL = "roboflow/potholes-detection-d4rma"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def source_key(dataset: str, filename: str) -> str:
    """Group Roboflow augmentations of one photo: 'img_0001_jpg.rf.<hash>.jpg' -> 'img_0001'."""
    stem = filename.split(".rf.")[0]
    for suffix in ("_jpg", "_jpeg", "_png"):
        stem = stem.removesuffix(suffix)
    return f"{dataset}/{stem}"


def split_of(key: str) -> str:
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else ("val" if bucket < 80 else "test")


def yolo_lines_from_txt(text: str) -> list[str]:
    """Keep class-0 boxes; polygon rows (segment format) are reduced to their bbox."""
    out = []
    for row in text.splitlines():
        v = row.split()
        if len(v) < 5:
            continue
        nums = [float(x) for x in v[1:]]
        if len(nums) == 4:
            x, y, w, h = nums
        else:
            xs, ys = nums[0::2], nums[1::2]
            x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w > 0 and h > 0:
            out.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out


def yolo_lines_from_coco(anns: list[dict], width: int, height: int) -> list[str]:
    out = []
    for a in anns:
        x, y, w, h = a["bbox"]
        if w > 0 and h > 0:
            out.append(
                f"0 {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} "
                f"{w / width:.6f} {h / height:.6f}"
            )
    return out


def dhash(path: Path) -> int | None:
    """64-bit difference hash; robust to resizing / re-encoding (Roboflow stretches)."""
    import cv2
    import numpy as np

    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near_duplicates(
    candidates: list[int], reference: list[int], max_bits: int = 4
) -> set[int]:
    """Indices of candidates within `max_bits` Hamming distance of any reference hash."""
    import numpy as np

    if not candidates or not reference:
        return set()
    ref = np.array(reference, dtype=np.uint64)
    hits = set()
    for i, h in enumerate(candidates):
        x = np.bitwise_xor(ref, np.uint64(h))
        counts = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        if int(counts.min()) <= max_bits:
            hits.add(i)
    return hits


def collect(raw: Path) -> list[tuple[str, Path, list[str]]]:
    """(source_key, image_path, yolo_lines) for every close-up image."""
    items = []
    full = raw / SSAYL_FULL
    # The HF mirror is a 300-image subset of the same Roboflow project: same key namespace.
    if full.is_dir():
        ssayl_dirs = sorted(full.glob("*/images"))
    else:
        ssayl_dirs = sorted((raw / "ryukijano").glob("*/images"))
    for img in sorted(p for d in ssayl_dirs for p in d.iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        lines = (
            yolo_lines_from_txt(lab.read_text(encoding="utf-8"))
            if lab.is_file()
            else []
        )
        items.append((source_key("ryukijano", img.name), img, lines))
    for coco_path in sorted((raw / "keremberke").glob("*/_annotations.coco.json")):
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        by_img: dict[int, list[dict]] = defaultdict(list)
        for a in coco["annotations"]:
            by_img[a["image_id"]].append(a)
        for info in coco["images"]:
            img = coco_path.parent / info["file_name"]
            if img.is_file():
                lines = yolo_lines_from_coco(
                    by_img[info["id"]], info["width"], info["height"]
                )
                items.append((source_key("keremberke", img.name), img, lines))
    return items


def _put(
    img: Path, lines: list[str], images_dir: Path, labels_dir: Path, name: str
) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, images_dir / f"{name}{img.suffix.lower()}")
    (labels_dir / f"{name}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), "utf-8"
    )


def build(raw: Path, rdd: Path, out: Path, repeat: int) -> dict[str, int]:
    if out.exists():
        shutil.rmtree(out)
    counts: dict[str, int] = defaultdict(int)
    # One image per source photo (first by name); YOLO's fliplr covers the flipped copies.
    first: dict[str, tuple[str, Path, list[str]]] = {}
    for key, img, lines in collect(raw):
        first.setdefault(key, (key, img, lines))
    items = list(first.values())
    counts["source_photos"] = len(items)
    # Same photo uploaded under two names -> same group (exact dHash).
    hashes = [dhash(img) for _, img, _ in items]
    group_of: dict[int, str] = {}
    keys = []
    for (key, _, _), h in zip(items, hashes, strict=True):
        keys.append(group_of.setdefault(h, key) if h is not None else key)
    # Drop anything that is (nearly) an RDD evaluation image.
    rdd_eval = [
        h
        for split in ("val", "internal_test")
        if (rdd / "images" / split).is_dir()
        for p in sorted((rdd / "images" / split).iterdir())
        if (h := dhash(p)) is not None
    ]
    leaked = near_duplicates([h or 0 for h in hashes], rdd_eval)
    counts["dropped_rdd_eval_matches"] = len(leaked)
    for i, ((key, img, lines), group) in enumerate(zip(items, keys, strict=True)):
        if i in leaked:
            continue
        split = split_of(group)

        safe = (
            key.replace("/", "__")
            + "__"
            + hashlib.sha1(img.name.encode()).hexdigest()[:8]
        )
        _put(img, lines, out / "images" / split, out / "labels" / split, safe)
        counts[split] += 1
        counts[f"{split}_boxes"] += len(lines)
        if split == "train":
            for r in range(repeat):
                _put(
                    img,
                    lines,
                    out / "mix_train/images",
                    out / "mix_train/labels",
                    f"cu{r}_{safe}",
                )
    for img in sorted((rdd / "images/train").iterdir()):
        lab = rdd / "labels/train" / f"{img.stem}.txt"
        lines = lab.read_text(encoding="utf-8").splitlines() if lab.is_file() else []
        _put(
            img,
            lines,
            out / "mix_train/images",
            out / "mix_train/labels",
            f"rdd_{img.stem}",
        )
        counts["rdd_train"] += 1
    (out / "val_mix.txt").write_text(
        "\n".join(
            [str(p) for p in sorted((rdd / "images/val").iterdir())]
            + [str(p) for p in sorted((out / "images/val").iterdir())]
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "data_mix.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: mix_train/images\nval: val_mix.txt\nnames:\n  0: pothole\n",
        encoding="utf-8",
    )
    (out / "data_closeup.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: pothole\n",
        encoding="utf-8",
    )
    (out / "LICENSE_NOTICE.txt").write_text(
        "Close-up images: Roboflow Universe exports under CC BY 4.0 -\n"
        "  project-ssayl/potholes-detection-d4rma (Roboflow API export v1)\n"
        "  imacs-pothole-detection-wo8mu/pothole-detection-irkz9 (via HF "
        "keremberke/pothole-segmentation)\n"
        "RDD2022 images: Arya et al., CC BY-SA 4.0.\n",
        encoding="utf-8",
    )
    return dict(counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--rdd", type=Path, default=RDD)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--repeat", type=int, default=REPEAT)
    args = parser.parse_args(argv)
    if not args.raw.is_dir() or not (args.rdd / "images/train").is_dir():
        print(
            "ERROR: raw close-up data or RDD pothole_specialist dataset missing",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(build(args.raw, args.rdd, args.out, args.repeat), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
