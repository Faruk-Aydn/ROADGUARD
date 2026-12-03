"""Prepare downloaded local RDD2022 VOC XML data into leak-free RoadGuard YOLO splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from scripts.model_evaluation.dataset_audit import (
    DEFAULT_PHASH_THRESHOLD,
    EXPECTED_ROADGUARD_CLASSES,
    IMAGE_EXTENSIONS,
    audit_yolo_dataset,
)

RDD2022_TO_ROADGUARD_MAP: dict[str, int] = {
    "D00": 0,  # longitudinal_crack
    "D10": 1,  # transverse_crack
    "D20": 2,  # alligator_crack
    "D40": 3,  # pothole
}
ROADGUARD_CLASS_NAMES: dict[int, str] = dict(EXPECTED_ROADGUARD_CLASSES)
VALID_UNMAPPED_POLICIES = frozenset({"exclude", "drop_labels"})
_CLASS_PRIORITY_FOR_STRATUM = (3, 2, 1, 0)
_SEQUENCE_STEM_PATTERN = re.compile(
    r"^(?P<grp>(?:seq|sequence|video|trip|clip|cam|route)[_-]?[A-Za-z0-9]+)"
    r"[_-](?:frame|img|f)?\d+$",
    re.IGNORECASE,
)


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
    """Parsed annotations, label category, group metadata, and quality counters from one XML file."""

    boxes: tuple[YoloBox, ...]
    unmapped_classes: dict[str, int]
    invalid_boxes: int
    corrupt_xml: bool = False
    error_reason: str | None = None
    label_category: str = "clean_background"
    capture_group_hint: str | None = None


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    image_path: Path
    xml_path: Path
    country: str
    sha256: str
    boxes: tuple[YoloBox, ...]
    group_id: str
    group_source: str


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


def _extract_xml_group_hint(root: ET.Element) -> str | None:
    for tag in ("group", "sequence", "video_id", "trip_id", "sequence_id"):
        val = (root.findtext(tag) or "").strip()
        if val:
            return f"xml:{val}"
    source_node = root.find("source")
    if source_node is not None:
        for tag in ("sequence", "group", "video_id", "trip_id"):
            val = (source_node.findtext(tag) or "").strip()
            if val:
                return f"xml:{val}"
    return None


def parse_voc_xml(
    xml_path: Path,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> VocParseResult:
    """Parse one RDD2022 PASCAL VOC XML file strictly and classify supported/unmapped coverage."""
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

        if not (
            0.0 <= xc <= 1.0
            and 0.0 <= yc <= 1.0
            and 0.0 < bw <= 1.0
            and 0.0 < bh <= 1.0
        ):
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

    has_supported = len(boxes) > 0
    has_unmapped = sum(unmapped.values()) > 0
    if has_supported and has_unmapped:
        category = "mixed_supported_and_unmapped"
    elif has_unmapped and not has_supported:
        category = "unmapped_only"
    elif has_supported:
        category = "supported_only"
    else:
        category = "clean_background"

    return VocParseResult(
        boxes=tuple(boxes),
        unmapped_classes=dict(unmapped),
        invalid_boxes=invalid_boxes,
        label_category=category,
        capture_group_hint=_extract_xml_group_hint(root),
    )


def _find_matching_xml(img_path: Path, source_root: Path) -> Path | None:
    candidates: list[Path] = []
    parts_lower = [part.lower() for part in img_path.parts]
    if "images" in parts_lower:
        idx = len(parts_lower) - 1 - parts_lower[::-1].index("images")
        xml_parts = list(img_path.parts)
        prefix = Path(*xml_parts[:idx]) if idx > 0 else Path(".")
        rel_after_images = (
            Path(*xml_parts[idx + 1 :])
            if idx + 1 < len(xml_parts)
            else Path(img_path.name)
        )
        candidates.append(
            (prefix / "annotations" / "xmls" / rel_after_images).with_suffix(".xml")
        )
        candidates.append((prefix / "xmls" / rel_after_images).with_suffix(".xml"))
        candidates.append(
            (prefix / "annotations" / rel_after_images).with_suffix(".xml")
        )
        candidates.append(prefix / "annotations" / "xmls" / f"{img_path.stem}.xml")
        candidates.append(prefix / "xmls" / f"{img_path.stem}.xml")

    candidates.append(img_path.with_suffix(".xml"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate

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


def _extract_capture_group(
    img_path: Path,
    xml_group_hint: str | None,
    country: str,
    sha256: str,
) -> tuple[str, str]:
    """Identify capture/sequence group ID from XML metadata, subfolder, or filename prefix."""
    if xml_group_hint:
        return f"{country}::{xml_group_hint}", "xml_metadata"

    parent_name = img_path.parent.name
    if parent_name.lower() not in {"images", "train", "val", "default"}:
        return f"{country}::dir:{parent_name}", "subdirectory"

    match = _SEQUENCE_STEM_PATTERN.match(img_path.stem)
    if match:
        grp = match.group("grp").lower()
        return f"{country}::stem:{grp}", "filename_prefix"

    return f"{country}::img:{sha256}", "none"


def _select_group_stratum(country: str, group_items: list[_PreparedCandidate]) -> str:
    present = {box.class_id for item in group_items for box in item.boxes}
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


def _build_stratification_diagnostics(
    split_box_counters: dict[str, Counter[int]],
    target_ratios: dict[str, float],
) -> dict[str, Any]:
    per_class: dict[str, dict[str, Any]] = {}
    max_deviation = 0.0

    for cid in sorted(ROADGUARD_CLASS_NAMES):
        cls_name = ROADGUARD_CLASS_NAMES[cid]
        total_cls_boxes = sum(
            split_box_counters[sp].get(cid, 0) for sp in split_box_counters
        )
        if total_cls_boxes == 0:
            per_class[cls_name] = {
                "total_boxes": 0,
                "actual_ratios": {sp: None for sp in target_ratios},
                "max_deviation_from_target": None,
            }
            continue

        actual_ratios: dict[str, float] = {}
        cls_devs: list[float] = []
        for sp, target in target_ratios.items():
            ratio = round(split_box_counters[sp].get(cid, 0) / total_cls_boxes, 4)
            actual_ratios[sp] = ratio
            dev = round(abs(ratio - target), 4)
            cls_devs.append(dev)
            max_deviation = max(max_deviation, dev)

        per_class[cls_name] = {
            "total_boxes": total_cls_boxes,
            "actual_ratios": actual_ratios,
            "max_deviation_from_target": max(cls_devs),
        }

    return {
        "strategy": "group_aware_country_and_rarest_class_priority",
        "rare_class_priority_order": [
            ROADGUARD_CLASS_NAMES[cid] for cid in _CLASS_PRIORITY_FOR_STRATUM
        ],
        "target_ratios": target_ratios,
        "per_class_distribution_across_splits": per_class,
        "max_observed_deviation": round(max_deviation, 4),
    }


def prepare_rdd2022_yolo(
    source_root: Path | str,
    output_root: Path | str,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    unmapped_policy: str = "exclude",
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
) -> dict[str, Any]:
    """Convert local RDD2022 VOC XML data into leak-free train/validation/internal_test YOLO splits."""
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("train/val/test oranlarının tamamı sıfırdan büyük olmalıdır.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio toplamı 1.0 olmalıdır.")
    if unmapped_policy not in VALID_UNMAPPED_POLICIES:
        raise ValueError(
            f"Geçersiz unmapped_policy='{unmapped_policy}'. İzin verilenler: {sorted(VALID_UNMAPPED_POLICIES)}"
        )

    src = Path(source_root).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Kaynak RDD2022 dizini bulunamadı: {src}")

    out = Path(output_root).resolve()

    all_images = sorted(
        p
        for p in src.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    blind_test_skipped = 0
    missing_xml_skipped = 0
    corrupt_images_skipped = 0
    corrupt_xml_skipped = 0
    duplicate_images_skipped = 0
    excluded_mixed_unmapped = 0
    excluded_unmapped_only = 0
    invalid_boxes_total = 0

    category_counts: Counter[str] = Counter()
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
        category_counts[parsed.label_category] += 1

        if parsed.label_category == "unmapped_only":
            excluded_unmapped_only += 1
            continue
        if (
            parsed.label_category == "mixed_supported_and_unmapped"
            and unmapped_policy == "exclude"
        ):
            excluded_mixed_unmapped += 1
            continue

        country = _extract_country_label(img_path, src)
        group_id, group_source = _extract_capture_group(
            img_path,
            parsed.capture_group_hint,
            country,
            digest,
        )
        candidates.append(
            _PreparedCandidate(
                image_path=img_path,
                xml_path=xml_path,
                country=country,
                sha256=digest,
                boxes=parsed.boxes,
                group_id=group_id,
                group_source=group_source,
            )
        )

    if not candidates:
        raise ValueError(
            f"Seçilen politikayla geçerli etiketli RDD2022 örneği kalmadı: {src}"
        )

    # Cluster atomically by capture group so multi-frame sequences never span splits.
    grouped_candidates: dict[str, list[_PreparedCandidate]] = defaultdict(list)
    for item in candidates:
        grouped_candidates[item.group_id].append(item)

    groups_by_stratum: dict[str, list[list[_PreparedCandidate]]] = defaultdict(list)
    for group_id in sorted(grouped_candidates):
        grp_items = grouped_candidates[group_id]
        stratum_key = _select_group_stratum(grp_items[0].country, grp_items)
        groups_by_stratum[stratum_key].append(grp_items)

    rng = random.Random(seed)
    splits: dict[str, list[_PreparedCandidate]] = {
        "train": [],
        "validation": [],
        "internal_test": [],
    }
    group_split_membership: dict[str, set[str]] = defaultdict(set)

    for stratum_key in sorted(groups_by_stratum):
        group_list = list(groups_by_stratum[stratum_key])
        rng.shuffle(group_list)
        n_train, n_val, n_test = _allocate_split_counts(
            len(group_list), train_ratio, val_ratio
        )
        allocations = {
            "train": group_list[:n_train],
            "validation": group_list[n_train : n_train + n_val],
            "internal_test": group_list[n_train + n_val : n_train + n_val + n_test],
        }
        for sp_name, sp_groups in allocations.items():
            for grp_items in sp_groups:
                splits[sp_name].extend(grp_items)
                group_split_membership[grp_items[0].group_id].add(sp_name)

    split_dir_map = {
        "train": "train",
        "validation": "val",
        "internal_test": "internal_test",
    }
    for dir_name in split_dir_map.values():
        (out / "images" / dir_name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / dir_name).mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    split_stats: dict[str, dict[str, Any]] = {}
    split_box_counters: dict[str, Counter[int]] = {}

    for sp_name, dir_name in split_dir_map.items():
        box_counter: Counter[int] = Counter()
        country_counter: Counter[str] = Counter()
        empty_labels = 0
        for item in splits[sp_name]:
            country_counter[item.country] += 1
            stem = item.image_path.stem
            if stem in used_stems:
                stem = f"{item.country}_{item.image_path.stem}_{item.sha256[:8]}"
            used_stems.add(stem)

            target_img = (
                out / "images" / dir_name / f"{stem}{item.image_path.suffix.lower()}"
            )
            target_lbl = out / "labels" / dir_name / f"{stem}.txt"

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

        split_box_counters[sp_name] = box_counter
        total_sp_boxes = sum(box_counter.values())
        pothole_share = (
            round(box_counter.get(3, 0) / total_sp_boxes, 4)
            if total_sp_boxes > 0
            else None
        )
        split_stats[sp_name] = {
            "directory": f"images/{dir_name}",
            "is_official_rdd2022_test": False,
            "images": len(splits[sp_name]),
            "empty_label_files": empty_labels,
            "total_boxes": total_sp_boxes,
            "pothole_box_share": pothole_share,
            "boxes_per_class": {
                ROADGUARD_CLASS_NAMES[cid]: box_counter.get(cid, 0)
                for cid in sorted(ROADGUARD_CLASS_NAMES)
            },
            "countries": dict(sorted(country_counter.items())),
        }

    data_yaml_content = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/internal_test",
        "names": ROADGUARD_CLASS_NAMES,
    }
    data_yaml_path = out / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_yaml_content, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    multi_image_groups = sum(1 for grp in grouped_candidates.values() if len(grp) > 1)
    detected_group_sources = sorted(
        {item.group_source for item in candidates if item.group_source != "none"}
    )
    cross_split_group_violations = sum(
        1 for split_set in group_split_membership.values() if len(split_set) > 1
    )
    if detected_group_sources:
        group_note = (
            f"Grup/sekans metaverisi tespit edildi ({', '.join(detected_group_sources)}); "
            f"{multi_image_groups} çoklu grup atomik olarak tek split'e atandı."
        )
    else:
        group_note = (
            "Kaynak dosya adlarında, alt dizinlerde veya XML metaverisinde güvenilir çekim "
            "grubu/sekans bilgisi bulunamadı; görseller tekil birim olarak bölündü ve "
            "sızıntı kontrolü SHA256 + dHash ile desteklendi."
        )

    post_audit = audit_yolo_dataset(
        data_yaml_path,
        verify_images=False,
        phash_threshold=phash_threshold,
        enable_phash=True,
    )

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_root": str(src),
        "output_root": str(out),
        "data_yaml_path": str(data_yaml_path),
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "internal_test": test_ratio,
        },
        "internal_test_note": (
            "`internal_test` split'i kamuya açık etiketli RDD2022 train havuzunun ayrılmış %15'lik "
            "parçasıdır; resmî etiketsiz RDD2022 test kümesi DEĞİLDİR ve eğitim/eşik seçiminde kullanılmaz."
        ),
        "unmapped_policy": unmapped_policy,
        "class_mapping": RDD2022_TO_ROADGUARD_MAP,
        "roadguard_classes": ROADGUARD_CLASS_NAMES,
        "prepared_unique_images": len(candidates),
        "label_policy_summary": {
            "supported_only_images": category_counts.get("supported_only", 0),
            "clean_background_images": category_counts.get("clean_background", 0),
            "mixed_supported_and_unmapped_images": category_counts.get(
                "mixed_supported_and_unmapped", 0
            ),
            "unmapped_only_images": category_counts.get("unmapped_only", 0),
        },
        "skipped": {
            "blind_test_images": blind_test_skipped,
            "missing_xml_images": missing_xml_skipped,
            "corrupt_images": corrupt_images_skipped,
            "corrupt_xml_files": corrupt_xml_skipped,
            "duplicate_sha256_images": duplicate_images_skipped,
            "excluded_mixed_unmapped_images": excluded_mixed_unmapped,
            "excluded_unmapped_only_images": excluded_unmapped_only,
            "invalid_boxes": invalid_boxes_total,
        },
        "unmapped_classes_logged": dict(sorted(unmapped_class_counts.items())),
        "group_splitting": {
            "group_metadata_detected": len(detected_group_sources) > 0,
            "group_sources": detected_group_sources,
            "total_groups": len(grouped_candidates),
            "multi_image_groups": multi_image_groups,
            "cross_split_group_violations": cross_split_group_violations,
            "note": group_note,
        },
        "splits": split_stats,
        "stratification_diagnostics": _build_stratification_diagnostics(
            split_box_counters,
            {
                "train": train_ratio,
                "validation": val_ratio,
                "internal_test": test_ratio,
            },
        ),
        "post_split_audit": {
            "roadguard_class_match": post_audit.roadguard_class_match,
            "sha256_cross_split_leaks": post_audit.duplicate_images_across_splits,
            "phash_threshold": post_audit.phash_threshold,
            "phash_candidates_across_splits": post_audit.near_duplicate_candidates_across_splits,
            "phash_candidates": [
                asdict(c) for c in post_audit.near_duplicate_candidates
            ],
        },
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
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="İndirilip açılmış RDD2022 kök dizini.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Çıktı YOLO dizini (ör. data/datasets/rdd2022_yolo).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Eğitim oranı (varsayılan: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Doğrulama oranı (varsayılan: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="İç test (internal_test) oranı (varsayılan: 0.15).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Rastgelelik tohumu (varsayılan: 42)."
    )
    parser.add_argument(
        "--unmapped-policy",
        choices=sorted(VALID_UNMAPPED_POLICIES),
        default="exclude",
        help="Desteklenen+desteklenmeyen karışık etiket politikası (varsayılan: exclude).",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=DEFAULT_PHASH_THRESHOLD,
        help=f"Split sonrası dHash benzerlik eşiği (varsayılan: {DEFAULT_PHASH_THRESHOLD}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run local RDD2022 preparation and print summary metrics."""
    args = parse_args(argv)
    summary = prepare_rdd2022_yolo(
        args.source,
        args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        unmapped_policy=args.unmapped_policy,
        phash_threshold=args.phash_threshold,
    )
    print(f"data.yaml: {summary['data_yaml_path']}")
    print(f"Prepared unique images: {summary['prepared_unique_images']}")
    print(f"Unmapped labels logged: {summary['unmapped_classes_logged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
