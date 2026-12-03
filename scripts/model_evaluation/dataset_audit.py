"""Audit YOLO-formatted datasets (RDD2022) for balance, corrupt images/labels, SHA256 leaks, and dHash candidates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
EXPECTED_ROADGUARD_CLASSES: dict[int, str] = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}
DEFAULT_PHASH_THRESHOLD = 6
_BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_BIT_POWERS = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))


@dataclass(frozen=True, slots=True)
class LabelIssue:
    """Single corrupt, out-of-range, or missing annotation/image issue."""

    split: str
    file_path: str
    line_number: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class SimilarityCandidate:
    """Perceptual-hash near-duplicate candidate requiring manual review (never auto-deleted)."""

    split_a: str
    path_a: str
    split_b: str
    path_b: str
    hamming_distance: int
    hash_algorithm: str = "dhash_64"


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
    corrupt_images: int = 0
    duplicate_images_within_split: int = 0


@dataclass(frozen=True, slots=True)
class DatasetAuditReport:
    """Complete audit report across dataset splits, imbalance, SHA256 leakage, and pHash candidates."""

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
    total_corrupt_images: int = 0
    duplicate_images_within_splits: int = 0
    roadguard_class_match: bool = False
    class_mismatch_details: tuple[str, ...] = ()
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD
    near_duplicate_candidates_across_splits: int = 0
    near_duplicate_candidates: tuple[SimilarityCandidate, ...] = ()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image_file(path: Path) -> tuple[bool, str | None]:
    """Validate that an image file is non-empty, readable, and decodable by PIL."""
    if not path.is_file():
        return False, "Görsel dosyası bulunamadı"
    if path.stat().st_size <= 0:
        return False, "Görsel dosyası boş (0 bayt)"
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                return False, f"Geçersiz görsel boyutu: {width}x{height}"
    except (UnidentifiedImageError, ModuleNotFoundError, OSError, ValueError) as exc:
        return False, f"Bozuk görsel ({type(exc).__name__})"
    return True, None


def compute_dhash64(path: Path) -> int | None:
    """Compute a 64-bit grayscale difference hash (dHash) resilient to resize/compression."""
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.int16)
    except (UnidentifiedImageError, ModuleNotFoundError, OSError, ValueError):
        return None

    diff_bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(64)
    return int(np.sum(_BIT_POWERS[diff_bits], dtype=np.uint64))


def _hamming_distances_u64(hash_val: int, candidates: np.ndarray) -> np.ndarray:
    xor_vals = np.bitwise_xor(candidates, np.uint64(hash_val))
    byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
    return _BYTE_POPCOUNT[byte_view].sum(axis=1, dtype=np.int32)


def _find_phash_candidates(
    entries_by_split: dict[str, list[tuple[Path, str, int]]],
    *,
    threshold: int,
    max_candidates: int,
) -> tuple[int, tuple[SimilarityCandidate, ...]]:
    """Find cross-split perceptual-hash matches whose SHA256 digests differ."""
    if threshold < 0:
        raise ValueError("phash_threshold 0 veya pozitif olmalıdır.")

    split_keys = list(entries_by_split.keys())
    total_count = 0
    collected: list[SimilarityCandidate] = []

    for i in range(len(split_keys)):
        s1 = split_keys[i]
        items1 = entries_by_split[s1]
        if not items1:
            continue
        for j in range(i + 1, len(split_keys)):
            s2 = split_keys[j]
            items2 = entries_by_split[s2]
            if not items2:
                continue
            hashes2 = np.array([item[2] for item in items2], dtype=np.uint64)
            for path1, sha1, dh1 in items1:
                dists = _hamming_distances_u64(dh1, hashes2)
                matched_indices = np.flatnonzero(dists <= threshold)
                for idx in matched_indices:
                    path2, sha2, _ = items2[int(idx)]
                    if sha1 == sha2:
                        continue
                    total_count += 1
                    if len(collected) < max_candidates:
                        collected.append(
                            SimilarityCandidate(
                                split_a=s1,
                                path_a=str(path1),
                                split_b=s2,
                                path_b=str(path2),
                                hamming_distance=int(dists[int(idx)]),
                            )
                        )

    return total_count, tuple(collected)


def _compare_roadguard_classes(
    class_names: dict[int, str],
) -> tuple[bool, tuple[str, ...]]:
    """Verify exact ID-to-name alignment against RoadGuard's 4 canonical classes."""
    details: list[str] = []
    for cid, expected_name in EXPECTED_ROADGUARD_CLASSES.items():
        actual_name = class_names.get(cid)
        if actual_name is None:
            details.append(f"Eksik sınıf ID {cid} (beklenen: '{expected_name}')")
        elif actual_name != expected_name:
            details.append(
                f"Sınıf ID {cid} uyuşmuyor: beklenen '{expected_name}', bulunan '{actual_name}'"
            )

    extra_ids = sorted(set(class_names.keys()) - set(EXPECTED_ROADGUARD_CLASSES.keys()))
    for cid in extra_ids:
        details.append(f"Beklenmeyen ekstra sınıf ID {cid}: '{class_names[cid]}'")

    return len(details) == 0, tuple(details)


def _parse_class_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError("data.yaml içindeki 'names' alanı liste veya sözlük olmalıdır.")


def _resolve_split_dir(dataset_root: Path, raw_entry: str) -> Path:
    entry = Path(raw_entry)
    return entry if entry.is_absolute() else (dataset_root / entry).resolve()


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
        lines = [
            line.strip() for line in split_path.read_text(encoding="utf-8").splitlines()
        ]
        return [Path(line) for line in lines if line]
    if not split_path.is_dir():
        return []
    return sorted(
        p
        for p in split_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _label_path_for_image(
    image_path: Path, images_root: Path, labels_root: Path
) -> Path:
    try:
        rel = image_path.relative_to(images_root)
        return (labels_root / rel).with_suffix(".txt")
    except ValueError:
        return image_path.with_suffix(".txt")


def audit_yolo_dataset(
    data_yaml_path: Path | str,
    *,
    max_issues: int = 50,
    verify_images: bool = True,
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    enable_phash: bool = True,
    max_similarity_candidates: int = 50,
) -> DatasetAuditReport:
    """Audit train/val/test splits of a YOLO dataset YAML for integrity, SHA256 leakage, and dHash candidates."""
    if phash_threshold < 0:
        raise ValueError("phash_threshold 0 veya pozitif olmalıdır.")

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
    roadguard_class_match, class_mismatch_details = _compare_roadguard_classes(
        class_names
    )

    split_reports: list[SplitAuditStats] = []
    hashes_by_split: dict[str, set[str]] = {}
    dhashes_by_split: dict[str, list[tuple[Path, str, int]]] = {}
    combined_box_counts: dict[int, int] = {cid: 0 for cid in class_names}

    for split_name in ("train", "val", "internal_test", "test"):
        raw_split = raw_cfg.get(split_name)
        if not raw_split:
            continue
        if (
            split_name == "test"
            and "internal_test" in raw_cfg
            and raw_cfg["internal_test"]
        ):
            continue

        split_images_dir = _resolve_split_dir(dataset_root, str(raw_split))
        images = _collect_images(split_images_dir)
        labels_root = _infer_labels_dir(split_images_dir)

        split_hashes: set[str] = set()
        split_dhash_entries: list[tuple[Path, str, int]] = []
        duplicate_within = 0
        corrupt_images = 0
        missing_labels = 0
        empty_labels = 0
        corrupt_lines = 0
        label_file_count = 0
        total_split_boxes = 0
        box_counts = {cid: 0 for cid in class_names}
        image_counts = {cid: 0 for cid in class_names}
        issues: list[LabelIssue] = []

        for img_path in images:
            digest = ""
            if img_path.is_file():
                digest = _sha256_file(img_path)
                if digest in split_hashes:
                    duplicate_within += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(
                                split_name,
                                str(img_path),
                                None,
                                "Split içinde yinelenen görsel (SHA256 çakışması)",
                            )
                        )
                else:
                    split_hashes.add(digest)

            img_ok = True
            if verify_images:
                ok_img, img_err = _verify_image_file(img_path)
                if not ok_img:
                    img_ok = False
                    corrupt_images += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(
                                split_name,
                                str(img_path),
                                None,
                                img_err or "Bozuk görsel",
                            )
                        )

            if enable_phash and img_ok and img_path.is_file():
                dhash_val = compute_dhash64(img_path)
                if dhash_val is not None:
                    split_dhash_entries.append((img_path, digest, dhash_val))

            lbl_path = _label_path_for_image(img_path, split_images_dir, labels_root)
            if not lbl_path.is_file():
                missing_labels += 1
                if len(issues) < max_issues:
                    issues.append(
                        LabelIssue(
                            split_name, str(lbl_path), None, "Etiket dosyası eksik"
                        )
                    )
                continue

            label_file_count += 1
            raw_lines = lbl_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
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
                            LabelIssue(
                                split_name,
                                str(lbl_path),
                                line_idx,
                                "5 sütun bekleniyor",
                            )
                        )
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(val) for val in parts[1:5])
                except ValueError:
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(
                                split_name,
                                str(lbl_path),
                                line_idx,
                                "Sayısal format bozuk",
                            )
                        )
                    continue

                if cid not in valid_class_ids:
                    corrupt_lines += 1
                    if len(issues) < max_issues:
                        issues.append(
                            LabelIssue(
                                split_name,
                                str(lbl_path),
                                line_idx,
                                f"Geçersiz sınıf: {cid}",
                            )
                        )
                    continue

                if not (
                    0.0 <= xc <= 1.0
                    and 0.0 <= yc <= 1.0
                    and 0.0 < bw <= 1.0
                    and 0.0 < bh <= 1.0
                ):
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
        dhashes_by_split[split_name] = split_dhash_entries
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
                corrupt_images=corrupt_images,
                duplicate_images_within_split=duplicate_within,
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

    near_count = 0
    near_candidates: tuple[SimilarityCandidate, ...] = ()
    if enable_phash:
        near_count, near_candidates = _find_phash_candidates(
            dhashes_by_split,
            threshold=phash_threshold,
            max_candidates=max_similarity_candidates,
        )

    total_images = sum(s.image_count for s in split_reports)
    total_boxes = sum(s.total_boxes for s in split_reports)
    total_corrupt_images = sum(s.corrupt_images for s in split_reports)
    duplicate_within_total = sum(s.duplicate_images_within_split for s in split_reports)

    nonzero_counts = [cnt for cnt in combined_box_counts.values() if cnt > 0]
    imbalance_ratio: float | None = None
    if len(nonzero_counts) >= 2:
        imbalance_ratio = round(
            max(combined_box_counts.values()) / max(1, min(nonzero_counts)), 2
        )

    pothole_share: float | None = None
    if total_boxes > 0:
        pothole_ids = [
            cid for cid, name in class_names.items() if name.lower() == "pothole"
        ]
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
        total_corrupt_images=total_corrupt_images,
        duplicate_images_within_splits=duplicate_within_total,
        roadguard_class_match=roadguard_class_match,
        class_mismatch_details=class_mismatch_details,
        phash_threshold=phash_threshold,
        near_duplicate_candidates_across_splits=near_count,
        near_duplicate_candidates=near_candidates,
    )


def audit_workspace_datasets(
    repo_root: Path | str,
    *,
    data_yaml_path: Path | str | None = None,
    verify_images: bool = True,
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    enable_phash: bool = True,
) -> dict[str, Any]:
    """Audit explicit `data.yaml` or scan workspace dataset directories without faking missing data."""
    root = Path(repo_root).resolve()
    now_utc = datetime.now(UTC).isoformat()

    if data_yaml_path is not None:
        report = audit_yolo_dataset(
            data_yaml_path,
            verify_images=verify_images,
            phash_threshold=phash_threshold,
            enable_phash=enable_phash,
        )
        return {
            "status": "audited",
            "generated_at_utc": now_utc,
            "checked_directories": [str(Path(data_yaml_path).resolve().parent)],
            "found_data_yamls": [report.data_yaml_path],
            "expected_roadguard_classes": EXPECTED_ROADGUARD_CLASSES,
            "phash_config": {
                "enabled": enable_phash,
                "threshold": phash_threshold,
                "algorithm": "dhash_64",
            },
            "audit": asdict(report),
            "notes": [
                "Denetim gerçek data.yaml dosyası ve disk üzerindeki görsel/etiket dosyalarıyla çalıştırıldı."
            ],
        }

    search_dirs = [root / "data" / "datasets", root / "training" / "datasets"]
    found_yamls: list[Path] = []
    for directory in search_dirs:
        if directory.is_dir():
            found_yamls.extend(sorted(directory.rglob("data.yaml")))

    if not found_yamls:
        return {
            "status": "dataset_missing",
            "generated_at_utc": now_utc,
            "checked_directories": [str(d) for d in search_dirs],
            "found_data_yamls": [],
            "expected_roadguard_classes": EXPECTED_ROADGUARD_CLASSES,
            "phash_config": {
                "enabled": enable_phash,
                "threshold": phash_threshold,
                "algorithm": "dhash_64",
            },
            "audit": None,
            "notes": [
                "Çalışma alanında YOLO formatlı etiketli RDD2022 veri seti (data.yaml) bulunmadı.",
                "Veri seti büyük (12.36 GB) olduğu için otomatik indirme yapılmadı.",
                "Önce resmi Figshare/CRDDC kaynağı indirildikten sonra `prepare_rdd2022.py` ile YOLO formatına çevrilip `run_dataset_audit.py --data ...` çalıştırılmalıdır.",
            ],
        }

    selected_yaml = found_yamls[0]
    report = audit_yolo_dataset(
        selected_yaml,
        verify_images=verify_images,
        phash_threshold=phash_threshold,
        enable_phash=enable_phash,
    )
    notes = [f"Bulunan data.yaml dosyalarından ilki denetlendi: {selected_yaml}"]
    if len(found_yamls) > 1:
        notes.append(
            f"Ek data.yaml dosyaları tespit edildi ({len(found_yamls)} adet); yalnızca ilki raporlandı."
        )

    return {
        "status": "audited",
        "generated_at_utc": now_utc,
        "checked_directories": [str(d) for d in search_dirs],
        "found_data_yamls": [str(p) for p in found_yamls],
        "expected_roadguard_classes": EXPECTED_ROADGUARD_CLASSES,
        "phash_config": {
            "enabled": enable_phash,
            "threshold": phash_threshold,
            "algorithm": "dhash_64",
        },
        "audit": asdict(report),
        "notes": notes,
    }


def render_dataset_audit_markdown(payload: dict[str, Any]) -> str:
    """Render a clean Markdown report from `audit_workspace_datasets` payload."""
    phash_cfg = payload.get("phash_config") or {}
    lines: list[str] = [
        "# RoadGuard — A6.2 Veri Seti Denetim Raporu",
        "",
        f"**Oluşturulma Zamanı (UTC):** `{payload['generated_at_utc']}`",
        f"**Denetim Durumu:** `{payload['status']}`",
        (
            f"**Perceptual Hash Ayarı:** `{phash_cfg.get('algorithm', 'dhash_64')}` "
            f"(etkin: `{phash_cfg.get('enabled', True)}`, "
            f"eşik Hamming <= `{phash_cfg.get('threshold', DEFAULT_PHASH_THRESHOLD)}`)"
        ),
        "",
        "## 1. Taranan Dizinler ve Beklenen Sınıf Şeması",
        "",
    ]
    for directory in payload.get("checked_directories", []):
        lines.append(f"- **Taranan Dizin:** `{directory}`")

    lines.append("- **Beklenen RoadGuard Sınıfları:**")
    for cid, name in sorted(
        payload.get("expected_roadguard_classes", {}).items(), key=lambda x: int(x[0])
    ):
        lines.append(f"  - `{cid}`: `{name}`")

    audit = payload.get("audit")
    if audit is None:
        lines.extend(
            [
                "",
                "## 2. Denetim Sonucu",
                "",
                "> [!WARNING]",
                "> Depoda etiketli RDD2022 (`data.yaml`) veri seti bulunmadığından görsel/etiket istatistiği üretilmemiştir.",
                "",
            ]
        )
        for note in payload.get("notes", []):
            lines.append(f"- {note}")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "",
            "## 2. Özet Denetim Metrikleri",
            "",
            f"- **YAML Yolu:** `{audit['data_yaml_path']}`",
            f"- **Toplam Görsel:** `{audit['total_images']}`",
            f"- **Toplam Kutu (BBox):** `{audit['total_boxes']}`",
            f"- **Bozuk Görsel:** `{audit.get('total_corrupt_images', 0)}`",
            f"- **Split İçi Yinelenen Görsel (SHA256 Kesin Kopya):** `{audit.get('duplicate_images_within_splits', 0)}`",
            f"- **Split Arası Veri Sızıntısı (SHA256 Kesin Kopya):** `{audit['duplicate_images_across_splits']}`",
            f"- **Split Arası Perceptual Hash Benzerlik Adayı (Manuel İnceleme, dHash <= {audit.get('phash_threshold', DEFAULT_PHASH_THRESHOLD)}):** `{audit.get('near_duplicate_candidates_across_splits', 0)}`",
            f"- **RoadGuard Sınıf Uyumu:** `{audit.get('roadguard_class_match', False)}`",
            f"- **Sınıf Dengesizliği Oranı (max/min):** `{audit['imbalance_ratio']}`",
            f"- **Pothole Kutu Payı:** `{audit['pothole_box_share']}`",
            "",
        ]
    )

    mismatches = audit.get("class_mismatch_details") or []
    if mismatches:
        lines.append("### Sınıf Uyumsuzlukları")
        lines.append("")
        for msg in mismatches:
            lines.append(f"- {msg}")
        lines.append("")

    if audit.get("leaked_pairs"):
        lines.append("### SHA256 Kesin Kopya Sızıntıları")
        lines.append("")
        for pair in audit["leaked_pairs"]:
            lines.append(f"- `{pair}`")
        lines.append("")

    candidates = audit.get("near_duplicate_candidates") or []
    if candidates:
        lines.extend(
            [
                "### Perceptual Hash (dHash) Benzerlik Adayları (Otomatik Silinmez — Manuel İnceleme)",
                "",
                "| Split A | Dosya A | Split B | Dosya B | Hamming Mesafesi |",
                "|---|---|---|---|---:|",
            ]
        )
        for cand in candidates:
            lines.append(
                f"| {cand['split_a']} | `{Path(cand['path_a']).name}` | "
                f"{cand['split_b']} | `{Path(cand['path_b']).name}` | {cand['hamming_distance']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. Split Bazlı Ayrıntılar",
            "",
            "| Split | Görsel | Etiket Dosyası | Eksik Etiket | Boş Etiket | Bozuk Satır | Bozuk Görsel | İçi Yinelenen | Toplam BBox |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in audit.get("splits", []):
        lines.append(
            f"| {split['split']} | {split['image_count']} | {split['label_file_count']} | "
            f"{split['missing_label_files']} | {split['empty_label_files']} | "
            f"{split['corrupt_label_lines']} | {split.get('corrupt_images', 0)} | "
            f"{split.get('duplicate_images_within_split', 0)} | {split['total_boxes']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Sınıf Dağılımı",
            "",
            "| Split | ID | Sınıf | Görsel Sayısı | Kutu (BBox) Sayısı |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for split in audit.get("splits", []):
        for cls_row in split.get("per_class", []):
            lines.append(
                f"| {split['split']} | {cls_row['class_id']} | {cls_row['class_name']} | "
                f"{cls_row['image_count']} | {cls_row['box_count']} |"
            )

    return "\n".join(lines) + "\n"


def write_dataset_audit_reports(
    payload: dict[str, Any],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write `dataset_audit_report.json` and `dataset_audit_report.md`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dataset_audit_report.json"
    md_path = out_dir / "dataset_audit_report.md"

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_dataset_audit_markdown(payload), encoding="utf-8")
    return json_path, md_path
