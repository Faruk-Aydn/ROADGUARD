"""Prepare downloaded local RDD2022 VOC XML data into leak-free RoadGuard YOLO splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from scripts.model_evaluation.dataset_audit import (
    EXPECTED_ROADGUARD_CLASSES,
    IMAGE_EXTENSIONS,
)

RDD2022_TO_ROADGUARD_MAP: dict[str, int] = {
    "D00": 0,  # longitudinal_crack
    "D10": 1,  # transverse_crack
    "D20": 2,  # alligator_crack
    "D40": 3,  # pothole
}
ROADGUARD_CLASS_NAMES: dict[int, str] = dict(EXPECTED_ROADGUARD_CLASSES)
_CLASS_PRIORITY_FOR_STRATUM = (3, 2, 1, 0)


@dataclass(frozen=True, slots=True)
class YoloBox:
    """Single normalized YOLO bounding box `(class_id, xc, yc, bw, bh)`."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )


@dataclass(frozen=True, slots=True)
class VocParseResult:
    """Parsed annotations and quality counters from one PASCAL VOC XML file."""

    boxes: tuple[YoloBox, ...]
    unmapped_classes: dict[str, int]
    invalid_boxes: int
    corrupt_xml: bool = False
    error_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    image_path: Path
    xml_path: Path
    country: str
    sha256: str
    boxes: tuple[YoloBox, ...]
    stratum_key: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _read_image_dimensions(path: Path) -> tuple[int, int] | None:
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
        if width <= 0 or height <= 0:
            return None
        return width, height
    except (UnidentifiedImageError, ModuleNotFoundError, OSError, ValueError):
        return None


def parse_voc_xml(
    xml_path: Path,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> VocParseResult:
    """Parse one RDD2022 PASCAL VOC XML file strictly without silently remapping unknown labels."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError) as exc:
        return VocParseResult(
            boxes=(),
            unmapped_classes={},
            invalid_boxes=0,
            corrupt_xml=True,
            error_reason=f"XML ayrıştırma hatası: {type(exc).__name__}",
        )

    width = image_width
    height = image_height
    size_node = root.find("size")
    if size_node is not None and (width is None or height is None):
        try:
            w_text = size_node.findtext("width")
            h_text = size_node.findtext("height")
            if width is None and w_text is not None:
                width = int(float(w_text))
            if height is None and h_text is not None:
                height = int(float(h_text))
        except ValueError:
            return VocParseResult(
                boxes=(),
                unmapped_classes={},
                invalid_boxes=0,
                corrupt_xml=True,
                error_reason="XML <size> alanı geçersiz",
            )

    if width is None or height is None or width <= 0 or height <= 0:
        return VocParseResult(
            boxes=(),
            unmapped_classes={},
            invalid_boxes=0,
            corrupt_xml=True,
            error_reason="Görsel genişlik/yükseklik bilgisi geçersiz",
        )

    boxes: list[YoloBox] = []
    unmapped: Counter[str] = Counter()
    invalid_boxes = 0

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        if raw_name not in RDD2022_TO_ROADGUARD_MAP:
            label_key = raw_name or "<empty>"
            unmapped[label_key] += 1
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            invalid_boxes += 1
            continue

        try:
            xmin = float(bndbox.findtext("xmin") or "")
            ymin = float(bndbox.findtext("ymin") or "")
            xmax = float(bndbox.findtext("xmax") or "")
            ymax = float(bndbox.findtext("ymax") or "")
        except ValueError:
            invalid_boxes += 1
            continue

        if not (
            math.isfinite(xmin)
            and math.isfinite(ymin)
            and math.isfinite(xmax)
            and math.isfinite(ymax)
            and 0.0 <= xmin < xmax <= float(width)
            and 0.0 <= ymin < ymax <= float(height)
        ):
            invalid_boxes += 1
            continue

        xc = ((xmin + xmax) / 2.0) / float(width)
        yc = ((ymin + ymax) / 2.0) / float(height)
        bw = (xmax - xmin) / float(width)
        bh = (ymax - ymin) / float(height)

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            invalid_boxes += 1
            continue

        boxes.append(
            YoloBox(
                class_id=RDD2022_TO_ROADGUARD_MAP[raw_name],
                x_center=xc,
                y_center=yc,
                width=bw,
                height=bh,
            )
        )

    return VocParseResult(
        boxes=tuple(boxes),
        unmapped_classes=dict(unmapped),
        invalid_boxes=invalid_boxes,
    )


def _find_matching_xml(img_path: Path, source_root: Path) -> Path | None:
    candidates: list[Path] = []
    parent_name = img_path.parent.name.lower()
    if parent_name == "images":
        candidates.append(img_path.parent.parent / "annotations" / "xmls" / f"{img_path.stem}.xml")
        candidates.append(img_path.parent.parent / "xmls" / f"{img_path.stem}.xml")
        candidates.append(img_path.parent.parent / "annotations" / f"{img_path.stem}.xml")
    candidates.append(img_path.with_suffix(".xml"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Fall back to searching sibling xml directories under the country/train folder
    try:
        rel = img_path.relative_to(source_root)
        if len(rel.parts) >= 2:
            top_dir = source_root / rel.parts[0]
            for sub in ("train/annotations/xmls", "annotations/xmls", "xmls"):
                alt = top_dir / sub / f"{img_path.stem}.xml"
                if alt.is_file():
                    return alt
    except ValueError:
        pass
    return None


def _is_blind_test_path(path: Path, source_root: Path) -> bool:
    rel_parts = [part.lower() for part in path.relative_to(source_root).parts[:-1]]
    return "test" in rel_parts


def _extract_country_label(img_path: Path, source_root: Path) -> str:
    rel_parts = img_path.relative_to(source_root).parts
    if len(rel_parts) >= 2 and rel_parts[0].lower() not in {"images", "train", "val"}:
        return rel_parts[0]
    return "default"


def _select_primary_stratum(country: str, boxes: tuple[YoloBox, ...]) -> str:
    present = {box.class_id for box in boxes}
    for cid in _CLASS_PRIORITY_FOR_STRATUM:
        if cid in present:
            return f"{country}::cls_{cid}"
    return f"{country}::background"


def _allocate_split_counts(
    total: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int, int]:
    if total == 0:
        return 0, 0, 0
    if total == 1:
        return 1, 0, 0
    if total == 2:
        return 1, 1, 0

    n_train = max(1, round(total * train_ratio))
    n_val = max(1, round(total * val_ratio))
    if n_train + n_val >= total:
        n_train = max(1, total - 2)
        n_val = 1
    n_test = total - n_train - n_val
    if n_test <= 0:
        n_train = max(1, n_train - 1)
        n_test = total - n_train - n_val
    return n_train, n_val, n_test


def prepare_rdd2022_yolo(
    source_root: Path | str,
    output_root: Path | str,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert local RDD2022 VOC XML data into leak-free YOLO train/val/test splits."""
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("train/val/test oranlarının tamamı sıfırdan büyük olmalıdır.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio toplamı 1.0 olmalıdır.")

    src = Path(source_root).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Kaynak RDD2022 dizini bulunamadı: {src}")

    out = Path(output_root).resolve()

    all_images = sorted(
        p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    blind_test_skipped = 0
    missing_xml_skipped = 0
    corrupt_images_skipped = 0
    corrupt_xml_skipped = 0
    duplicate_images_skipped = 0
    invalid_boxes_total = 0
    unmapped_class_counts: Counter[str] = Counter()

    seen_hashes: set[str] = set()
    candidates: list[_PreparedCandidate] = []

    for img_path in all_images:
        if _is_blind_test_path(img_path, src):
            blind_test_skipped += 1
            continue

        xml_path = _find_matching_xml(img_path, src)
        if xml_path is None:
            missing_xml_skipped += 1
            continue

        dims = _read_image_dimensions(img_path)
        if dims is None:
            corrupt_images_skipped += 1
            continue

        digest = _sha256_file(img_path)
        if digest in seen_hashes:
            duplicate_images_skipped += 1
            continue

        parsed = parse_voc_xml(xml_path, image_width=dims[0], image_height=dims[1])
        invalid_boxes_total += parsed.invalid_boxes
        for cls_name, count in parsed.unmapped_classes.items():
            unmapped_class_counts[cls_name] += count

        if parsed.corrupt_xml:
            corrupt_xml_skipped += 1
            continue

        seen_hashes.add(digest)
        country = _extract_country_label(img_path, src)
        candidates.append(
            _PreparedCandidate(
                image_path=img_path,
                xml_path=xml_path,
                country=country,
                sha256=digest,
                boxes=parsed.boxes,
                stratum_key=_select_primary_stratum(country, parsed.boxes),
            )
        )

    if not candidates:
        raise ValueError(f"Geçerli etiketli RDD2022 örneği bulunamadı: {src}")

    rng = random.Random(seed)
    by_stratum: dict[str, list[_PreparedCandidate]] = defaultdict(list)
    for item in candidates:
        by_stratum[item.stratum_key].append(item)

    splits: dict[str, list[_PreparedCandidate]] = {"train": [], "val": [], "test": []}
    for stratum_key in sorted(by_stratum):
        group = list(by_stratum[stratum_key])
        rng.shuffle(group)
        n_train, n_val, n_test = _allocate_split_counts(len(group), train_ratio, val_ratio)
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val : n_train + n_val + n_test])

    for split_name in ("train", "val", "test"):
        (out / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    split_stats: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "val", "test"):
        box_counter: Counter[int] = Counter()
        empty_labels = 0
        for item in splits[split_name]:
            stem = item.image_path.stem
            if stem in used_stems:
                stem = f"{item.country}_{item.image_path.stem}_{item.sha256[:8]}"
            used_stems.add(stem)

            target_img = out / "images" / split_name / f"{stem}{item.image_path.suffix.lower()}"
            target_lbl = out / "labels" / split_name / f"{stem}.txt"

            shutil.copy2(item.image_path, target_img)
            if item.boxes:
                target_lbl.write_text(
                    "\n".join(box.to_yolo_line() for box in item.boxes) + "\n",
                    encoding="utf-8",
                )
                for box in item.boxes:
                    box_counter[box.class_id] += 1
            else:
                target_lbl.write_text("", encoding="utf-8")
                empty_labels += 1

        split_stats[split_name] = {
            "images": len(splits[split_name]),
            "empty_label_files": empty_labels,
            "total_boxes": sum(box_counter.values()),
            "boxes_per_class": {
                ROADGUARD_CLASS_NAMES[cid]: box_counter.get(cid, 0)
                for cid in sorted(ROADGUARD_CLASS_NAMES)
            },
        }

    data_yaml_content = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": ROADGUARD_CLASS_NAMES,
    }
    data_yaml_path = out / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_yaml_content, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_root": str(src),
        "output_root": str(out),
        "data_yaml_path": str(data_yaml_path),
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "class_mapping": RDD2022_TO_ROADGUARD_MAP,
        "roadguard_classes": ROADGUARD_CLASS_NAMES,
        "prepared_unique_images": len(candidates),
        "skipped": {
            "blind_test_images": blind_test_skipped,
            "missing_xml_images": missing_xml_skipped,
            "corrupt_images": corrupt_images_skipped,
            "corrupt_xml_files": corrupt_xml_skipped,
            "duplicate_sha256_images": duplicate_images_skipped,
            "invalid_boxes": invalid_boxes_total,
        },
        "unmapped_classes_logged": dict(sorted(unmapped_class_counts.items())),
        "splits": split_stats,
    }
    summary_path = out / "preparation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for RDD2022 VOC -> RoadGuard YOLO conversion."""
    parser = argparse.ArgumentParser(
        description="Yerel RDD2022 (VOC XML) veri setini RoadGuard YOLO formatına ve sızıntısız split'lere dönüştürür.",
    )
    parser.add_argument("--source", type=Path, required=True, help="İndirilip açılmış RDD2022 kök dizini.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Çıktı YOLO dizini (ör. data/datasets/rdd2022_yolo).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Eğitim oranı (varsayılan: 0.70).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Doğrulama oranı (varsayılan: 0.15).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test oranı (varsayılan: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu (varsayılan: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run local RDD2022 preparation and print summary path."""
    args = parse_args(argv)
    summary = prepare_rdd2022_yolo(
        args.source,
        args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(f"data.yaml: {summary['data_yaml_path']}")
    print(f"Prepared unique images: {summary['prepared_unique_images']}")
    print(f"Unmapped labels logged: {summary['unmapped_classes_logged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
