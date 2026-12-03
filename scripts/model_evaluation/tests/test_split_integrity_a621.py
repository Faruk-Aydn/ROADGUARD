"""Synthetic unit tests for A6.2.1 split integrity, dHash similarity, group isolation, and label filtering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.model_evaluation.dataset_audit import audit_yolo_dataset
from scripts.model_evaluation.prepare_rdd2022 import prepare_rdd2022_yolo
from scripts.model_evaluation.run_split_integrity_report import (
    build_split_integrity_payload,
    write_split_integrity_reports,
)


def _save_patterned_jpeg(
    path: Path,
    pattern_seed: int,
    *,
    size: tuple[int, int] = (128, 96),
    quality: int = 95,
) -> None:
    """Create a macro-structured synthetic road scene with unique geometry per seed (no aliasing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    y_norm, x_norm = np.mgrid[0:h, 0:w].astype(np.float32)
    y_norm /= max(1, h - 1)
    x_norm /= max(1, w - 1)

    angle = pattern_seed * 0.37
    cx = 0.18 + 0.64 * ((pattern_seed * 0.381966) % 1.0)
    cy = 0.18 + 0.64 * ((pattern_seed * 0.618033) % 1.0)
    base = (
        120.0
        + 70.0 * np.sin(x_norm * 2.5 + angle)
        + 45.0 * np.cos(y_norm * 2.0 - angle)
    )
    # Add distinct dark pothole/patch ellipse at (cx, cy) so different seeds have distinct dHash bits
    dist = ((x_norm - cx) ** 2) / 0.04 + ((y_norm - cy) ** 2) / 0.03
    base = np.where(dist < 1.0, base * 0.35, base)

    u8 = np.clip(base, 0, 255).astype(np.uint8)
    rgb = np.stack([u8, np.clip(u8 * 0.9, 0, 255).astype(np.uint8), 255 - u8], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=quality)


def _write_voc_xml(
    path: Path,
    *,
    width: int = 128,
    height: int = 96,
    objects: list[tuple[str, tuple[int, int, int, int]]] | None = None,
    sequence_id: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seq_block = f"  <sequence>{sequence_id}</sequence>\n" if sequence_id else ""
    obj_blocks = []
    for name, (xmin, ymin, xmax, ymax) in objects or []:
        obj_blocks.append(
            f"  <object><name>{name}</name><bndbox>"
            f"<xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax>"
            f"</bndbox></object>"
        )
    xml = (
        f"<annotation>\n"
        f"{seq_block}"
        f"  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>\n"
        + "\n".join(obj_blocks)
        + "\n</annotation>\n"
    )
    path.write_text(xml, encoding="utf-8")


def test_sha256_exact_leak_vs_dhash_recompressed_candidate(tmp_path: Path) -> None:
    """Distinguish exact SHA256 duplicates from resized/re-compressed dHash candidates without deletion."""
    ds_root = tmp_path / "yolo_phash"
    for sp in ("train", "val"):
        (ds_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Exact copy across train <-> val (both SHA256 leak and dHash=0)
    exact_src = ds_root / "images" / "train" / "exact_a.jpg"
    _save_patterned_jpeg(exact_src, pattern_seed=10, size=(160, 120), quality=95)
    (ds_root / "images" / "val" / "exact_copy.jpg").write_bytes(exact_src.read_bytes())

    # Visually same image resized & re-compressed (different SHA256, tiny dHash distance)
    sim_train = ds_root / "images" / "train" / "road_orig.jpg"
    sim_val = ds_root / "images" / "val" / "road_recompressed.jpg"
    _save_patterned_jpeg(sim_train, pattern_seed=24, size=(200, 150), quality=95)
    with Image.open(sim_train) as orig_im:
        orig_im.resize((100, 75), Image.Resampling.BILINEAR).save(
            sim_val, format="JPEG", quality=35
        )
    assert sim_train.read_bytes() != sim_val.read_bytes()

    # Completely unrelated val image
    _save_patterned_jpeg(
        ds_root / "images" / "val" / "distinct.jpg", pattern_seed=51, size=(160, 120)
    )

    for sp_dir in (ds_root / "images" / "train", ds_root / "images" / "val"):
        lbl_dir = ds_root / "labels" / sp_dir.name
        for img in sp_dir.glob("*.jpg"):
            (lbl_dir / f"{img.stem}.txt").write_text(
                "3 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

    data_yaml = ds_root / "data.yaml"
    data_yaml.write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: longitudinal_crack\n"
        "  1: transverse_crack\n"
        "  2: alligator_crack\n"
        "  3: pothole\n",
        encoding="utf-8",
    )

    report = audit_yolo_dataset(data_yaml, phash_threshold=6)
    assert report.duplicate_images_across_splits == 1
    assert report.near_duplicate_candidates_across_splits == 1
    cand = report.near_duplicate_candidates[0]
    assert Path(cand.path_a).name == "road_orig.jpg"
    assert Path(cand.path_b).name == "road_recompressed.jpg"
    assert cand.hamming_distance <= 6
    # Near duplicates must NEVER be deleted automatically
    assert sim_train.is_file() and sim_val.is_file()

    # Configurable threshold: disabled / threshold=-1 or no-phash hides candidates
    strict_report = audit_yolo_dataset(data_yaml, phash_threshold=0, enable_phash=False)
    assert strict_report.duplicate_images_across_splits == 1
    assert strict_report.near_duplicate_candidates_across_splits == 0


def test_group_isolation_prevents_sequence_splitting_and_reports_absence(
    tmp_path: Path,
) -> None:
    """Keep capture-group frames atomic in one split and report clearly when group info is missing."""
    grouped_src = tmp_path / "grouped_raw"
    # Create 4 multi-frame groups in Japan (XML sequence metadata) and 4 in India (filename prefix)
    for grp_idx in range(4):
        for frame_idx in range(2):
            seed = grp_idx * 10 + frame_idx + 1
            jp_img = (
                grouped_src
                / "Japan"
                / "train"
                / "images"
                / f"jp_g{grp_idx}_f{frame_idx}.jpg"
            )
            _save_patterned_jpeg(jp_img, pattern_seed=seed)
            _write_voc_xml(
                grouped_src
                / "Japan"
                / "train"
                / "annotations"
                / "xmls"
                / f"jp_g{grp_idx}_f{frame_idx}.xml",
                objects=[("D40", (10, 10, 45, 45))],
                sequence_id=f"jp_trip_{grp_idx}",
            )

            in_stem = f"seqIn{grp_idx}_frame{frame_idx}"
            in_img = grouped_src / "India" / "train" / "images" / f"{in_stem}.jpg"
            _save_patterned_jpeg(in_img, pattern_seed=seed + 100)
            _write_voc_xml(
                grouped_src
                / "India"
                / "train"
                / "annotations"
                / "xmls"
                / f"{in_stem}.xml",
                objects=[("D00", (20, 10, 40, 80))],
            )

    grouped_out = tmp_path / "grouped_yolo"
    grouped_summary = prepare_rdd2022_yolo(grouped_src, grouped_out, seed=42)

    assert grouped_summary["group_splitting"]["group_metadata_detected"] is True
    assert grouped_summary["group_splitting"]["multi_image_groups"] == 8
    assert grouped_summary["group_splitting"]["cross_split_group_violations"] == 0

    # Verify physically on disk that both frames of any group live in the same split directory
    split_for_stem: dict[str, str] = {}
    for dir_name in ("train", "val", "internal_test"):
        for img_file in (grouped_out / "images" / dir_name).glob("*.jpg"):
            split_for_stem[img_file.stem] = dir_name

    for grp_idx in range(4):
        assert (
            split_for_stem[f"jp_g{grp_idx}_f0"] == split_for_stem[f"jp_g{grp_idx}_f1"]
        )
        assert (
            split_for_stem[f"seqIn{grp_idx}_frame0"]
            == split_for_stem[f"seqIn{grp_idx}_frame1"]
        )

    # Scenario without any capture group metadata
    ungrouped_src = tmp_path / "ungrouped_raw"
    for idx in range(5):
        img = ungrouped_src / "Japan" / "train" / "images" / f"random_{idx}.jpg"
        _save_patterned_jpeg(img, pattern_seed=idx + 200)
        _write_voc_xml(
            ungrouped_src
            / "Japan"
            / "train"
            / "annotations"
            / "xmls"
            / f"random_{idx}.xml",
            objects=[("D40", (10, 10, 40, 40))],
        )
    ungrouped_summary = prepare_rdd2022_yolo(
        ungrouped_src, tmp_path / "ungrouped_yolo", seed=42
    )
    assert ungrouped_summary["group_splitting"]["group_metadata_detected"] is False
    assert "bulunamadı" in ungrouped_summary["group_splitting"]["note"]


def test_unmapped_policy_corrupt_files_empty_labels_and_stratification_report(
    tmp_path: Path,
) -> None:
    """Cover mixed/unmapped-only exclusions, corrupt XML/image, clean empty labels, and split metrics."""
    raw = tmp_path / "comprehensive_raw"

    # Case A: Clean supported-only images across countries & classes (multi-label included)
    clean_specs = [
        (
            "Japan",
            "jp_pothole_1",
            [("D40", (10, 10, 50, 50)), ("D00", (60, 10, 80, 85))],
        ),
        ("Japan", "jp_pothole_2", [("D40", (15, 15, 45, 45))]),
        ("Japan", "jp_pothole_3", [("D40", (20, 20, 60, 60))]),
        ("Japan", "jp_crack_1", [("D10", (10, 30, 100, 50))]),
        ("Japan", "jp_crack_2", [("D20", (20, 20, 90, 70))]),
        ("India", "in_pothole_1", [("D40", (12, 12, 42, 42))]),
        ("India", "in_crack_1", [("D00", (25, 10, 45, 90))]),
        ("India", "in_crack_2", [("D10", (15, 40, 110, 60))]),
        (
            "India",
            "in_clean_empty",
            [],
        ),  # Clean background road (empty label preserved)
    ]
    for idx, (country, stem, objs) in enumerate(clean_specs, start=1):
        _save_patterned_jpeg(
            raw / country / "train" / "images" / f"{stem}.jpg", pattern_seed=idx * 3
        )
        _write_voc_xml(
            raw / country / "train" / "annotations" / "xmls" / f"{stem}.xml",
            objects=objs,
        )

    # Case B: Mixed supported + unmapped (D40 + D43) -> excluded under default 'exclude' policy
    _save_patterned_jpeg(
        raw / "Japan" / "train" / "images" / "mixed_d43.jpg", pattern_seed=301
    )
    _write_voc_xml(
        raw / "Japan" / "train" / "annotations" / "xmls" / "mixed_d43.xml",
        objects=[("D40", (10, 10, 40, 40)), ("D43", (50, 10, 90, 60))],
    )

    # Case C: Unmapped-only (D50 + Repair) -> always excluded (never turned into empty background)
    _save_patterned_jpeg(
        raw / "India" / "train" / "images" / "unmapped_only.jpg", pattern_seed=302
    )
    _write_voc_xml(
        raw / "India" / "train" / "annotations" / "xmls" / "unmapped_only.xml",
        objects=[("D50", (10, 10, 40, 40)), ("Repair", (50, 50, 90, 80))],
    )

    # Corrupt XML
    _save_patterned_jpeg(
        raw / "Japan" / "train" / "images" / "broken_xml_img.jpg", pattern_seed=303
    )
    broken_xml = raw / "Japan" / "train" / "annotations" / "xmls" / "broken_xml_img.xml"
    broken_xml.parent.mkdir(parents=True, exist_ok=True)
    broken_xml.write_text("<annotation><unclosed", encoding="utf-8")

    # Corrupt image
    bad_img = raw / "India" / "train" / "images" / "corrupt_img.jpg"
    bad_img.parent.mkdir(parents=True, exist_ok=True)
    bad_img.write_bytes(b"INVALID_JPEG_DATA")
    _write_voc_xml(
        raw / "India" / "train" / "annotations" / "xmls" / "corrupt_img.xml",
        objects=[("D00", (10, 10, 30, 60))],
    )

    out_dir = tmp_path / "prepared_out"
    summary = prepare_rdd2022_yolo(raw, out_dir, seed=42)

    assert summary["prepared_unique_images"] == 9
    assert summary["label_policy_summary"] == {
        "supported_only_images": 8,
        "clean_background_images": 1,
        "mixed_supported_and_unmapped_images": 1,
        "unmapped_only_images": 1,
    }
    assert summary["skipped"]["excluded_mixed_unmapped_images"] == 1
    assert summary["skipped"]["excluded_unmapped_only_images"] == 1
    assert summary["skipped"]["corrupt_xml_files"] == 1
    assert summary["skipped"]["corrupt_images"] == 1
    assert summary["unmapped_classes_logged"] == {"D43": 1, "D50": 1, "Repair": 1}

    # Explicit train / validation / internal_test checks
    assert set(summary["splits"].keys()) == {"train", "validation", "internal_test"}
    assert summary["splits"]["internal_test"]["is_official_rdd2022_test"] is False
    assert summary["splits"]["internal_test"]["directory"] == "images/internal_test"
    total_empty = sum(sp["empty_label_files"] for sp in summary["splits"].values())
    assert total_empty == 1
    assert "Japan" in summary["splits"]["train"]["countries"]
    assert "India" in summary["splits"]["train"]["countries"]
    assert summary["stratification_diagnostics"]["max_observed_deviation"] >= 0.0
    assert summary["post_split_audit"]["sha256_cross_split_leaks"] == 0
    assert summary["post_split_audit"]["roadguard_class_match"] is True

    # Verify report builder generates valid JSON & MD reports on this prepared dataset
    report_payload = build_split_integrity_payload(
        tmp_path,
        data_yaml_path=summary["data_yaml_path"],
        summary_json_path=out_dir / "preparation_summary.json",
    )
    json_path, md_path = write_split_integrity_reports(
        report_payload, tmp_path / "a621_reports"
    )
    parsed_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_report["status"] == "audited"
    assert parsed_report["dataset_audit"]["total_images"] == 9
    assert "internal_test" in md_path.read_text(encoding="utf-8")
