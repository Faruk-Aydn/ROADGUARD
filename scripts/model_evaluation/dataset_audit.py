"""Audit YOLO-formatted datasets (RDD2022) for balance, corrupt labels, and data leakage."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True, slots=True)
class LabelIssue:
    """Single corrupt, out-of-range, or missing annotation issue."""

    split: str
    file_path: str
    line_number: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class ClassSplitCounts:
    """Per-class image and bounding-box counts inside one dataset split."""

    class_id: int
    class_name: str
    image_count: int
    box_count: int


@dataclass(frozen=True, slots=True)
class SplitAuditStats:
    """Integrity and distribution statistics for a single split (`train`/`val`/`test`)."""

    split: str
    image_count: int
    label_file_count: int
    missing_label_files: int
    empty_label_files: int
    corrupt_label_lines: int
    total_boxes: int
    per_class: tuple[ClassSplitCounts, ...]
    sample_issues: tuple[LabelIssue, ...]


@dataclass(frozen=True, slots=True)
class DatasetAuditReport:
    """Complete audit report across dataset splits, imbalance, and cross-split leakage."""

    data_yaml_path: str
    dataset_root: str
    class_names: dict[int, str]
    splits: tuple[SplitAuditStats, ...]
    total_images: int
    total_boxes: int
    imbalance_ratio: float | None
    pothole_box_share: float | None
    duplicate_images_across_splits: int
    leaked_pairs: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_class_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError("data.yaml içindeki 'names' alanı liste veya sözlük olmalıdır.")


def _resolve_split_dir(dataset_root: Path, raw_entry: str) -> Path:
    entry = Path(raw_entry)
    candidate = entry if entry.is_absolute() else (dataset_root / entry).resolve()
    return candidate


def _infer_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    sibling = images_dir.parent / "labels"
    if sibling.is_dir():
        return sibling
    return images_dir


def _collect_images(split_path: Path) -> list[Path]:
    if split_path.is_file() and split_path.suffix.lower() == ".txt":
        lines = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines()]
        return [Path(line) for line in lines if line]
    if not split_path.is_dir():
        return []
    return sorted(
        p for p in split_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _label_path_for_image(image_path: Path, images_root: Path, labels_root: Path) -> Path:
    try:
        rel = image_path.relative_to(images_root)
        return (labels_root / rel).with_suffix(".txt")
    except ValueError:
        return image_path.with_suffix(".txt")


def audit_yolo_dataset(data_yaml_path: Path | str, *, max_issues: int = 50) -> DatasetAuditReport:
    """Audit train/val/test splits of a YOLO dataset YAML for integrity and data leakage."""
    yaml_path = Path(data_yaml_path).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Veri seti YAML dosyası bulunamadı: {yaml_path}")

    raw_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise TypeError(f"Geçersiz data.yaml yapısı: {yaml_path}")

    raw_root = raw_cfg.get("path")
    if raw_root:
        root_candidate = Path(str(raw_root))
        dataset_root = (
            root_candidate.resolve()
            if root_candidate.is_absolute()
            else (yaml_path.parent / root_candidate).resolve()
        )
    else:
        dataset_root = yaml_path.parent

    class_names = _parse_class_names(raw_cfg.get("names"))
    valid_class_ids = set(class_names.keys())

    split_reports: list[SplitAuditStats] = []
    hashes_by_split: dict[str, set[str]] = {}
    combined_box_counts: dict[int, int] = {cid: 0 for cid in class_names}

    for split_name in ("train", "val", "test"):
        raw_split = raw_cfg.get(split_name)
        if not raw_split:
            continue

        split_images_dir = _resolve_split_dir(dataset_root, str(raw_split))
        images = _collect_images(split_images_dir)
        labels_root = _infer_labels_dir(split_images_dir)

        split_hashes: set[str] = set()
        missing_labels = 0
        empty_labels = 0
        corrupt_lines = 0
        label_file_count = 0
        total_split_boxes = 0
        box_counts = {cid: 0 for cid in class_names}
        image_counts = {cid: 0 for cid in class_names}
        issues: list[LabelIssue] = []

        for img_path in images:
            if img_path.is_file():
                split_hashes.add(_sha256_file(img_path))

            lbl_path = _label_path_for_image(img_path, split_images_dir, labels_root)
            if not lbl_path.is_file():
                missing_labels += 1
                if len(issues) < max_issues:
                    issues.append(
                        LabelIssue(split_name, str(lbl_path), None, "Etiket dosyası eksik")
                    )
                continue

            label_file_count += 1
            raw_lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            non_empty_lines = [line.strip() for line in raw_lines if line.strip()]
            if not non_empty_lines:
                empty_labels += 1
                continue

            classes_in_image: set[int] = set()
            for line_idx, line_text in enumerate(raw_lines, start=1):
                stripped = line_text.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(split_name, str(lbl_path), line_idx, "5 sütun bekleniyor")
                        )
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(val) for val in parts[1:5])
                except ValueError:
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(split_name, str(lbl_path), line_idx, "Sayısal format bozuk")
                        )
                    continue

                if cid not in valid_class_ids:
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(split_name, str(lbl_path), line_idx, f"Geçersiz sınıf: {cid}")
                        )
                    continue

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(
                                split_name,
                                str(lbl_path),
                                line_idx,
                                "BBox koordinatları (0, 1] sınırları dışında",
                            )
                        )
                    continue

                box_counts[cid] += 1
                combined_box_counts[cid] += 1
                classes_in_image.add(cid)
                total_split_boxes += 1

            for cid in classes_in_image:
                image_counts[cid] += 1

        hashes_by_split[split_name] = split_hashes
        per_class = tuple(
            ClassSplitCounts(
                class_id=cid,
                class_name=class_names[cid],
                image_count=image_counts[cid],
                box_count=box_counts[cid],
            )
            for cid in sorted(class_names)
        )
        split_reports.append(
            SplitAuditStats(
                split=split_name,
                image_count=len(images),
                label_file_count=label_file_count,
                missing_label_files=missing_labels,
                empty_label_files=empty_labels,
                corrupt_label_lines=corrupt_lines,
                total_boxes=total_split_boxes,
                per_class=per_class,
                sample_issues=tuple(issues),
            )
        )

    leaked_pairs: list[str] = []
    leaked_hashes: set[str] = set()
    split_keys = list(hashes_by_split.keys())
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            s1, s2 = split_keys[i], split_keys[j]
            overlap = hashes_by_split[s1] & hashes_by_split[s2]
            if overlap:
                leaked_hashes.update(overlap)
                leaked_pairs.append(f"{s1}<->{s2}: {len(overlap)} ortak görsel")

    total_images = sum(s.image_count for s in split_reports)
    total_boxes = sum(s.total_boxes for s in split_reports)

    nonzero_counts = [cnt for cnt in combined_box_counts.values() if cnt > 0]
    imbalance_ratio: float | None = None
    if len(nonzero_counts) >= 2:
        imbalance_ratio = round(max(combined_box_counts.values()) / max(1, min(nonzero_counts)), 2)

    pothole_share: float | None = None
    if total_boxes > 0:
        pothole_ids = [cid for cid, name in class_names.items() if name.lower() == "pothole"]
        if pothole_ids:
            pothole_boxes = sum(combined_box_counts[cid] for cid in pothole_ids)
            pothole_share = round(pothole_boxes / total_boxes, 4)

    return DatasetAuditReport(
        data_yaml_path=str(yaml_path),
        dataset_root=str(dataset_root),
        class_names=class_names,
        splits=tuple(split_reports),
        total_images=total_images,
        total_boxes=total_boxes,
        imbalance_ratio=imbalance_ratio,
        pothole_box_share=pothole_share,
        duplicate_images_across_splits=len(leaked_hashes),
        leaked_pairs=tuple(leaked_pairs),
    )
