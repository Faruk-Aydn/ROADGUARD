"""Unit tests for A6.2 dataset audit extensions, workspace reporting, and RDD2022 VOC->YOLO preparation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.model_evaluation.dataset_audit import (
    EXPECTED_ROADGUARD_CLASSES,
    audit_workspace_datasets,
    audit_yolo_dataset,
    write_dataset_audit_reports,
)
from scripts.model_evaluation.prepare_rdd2022 import parse_voc_xml, prepare_rdd2022_yolo
from scripts.model_evaluation.run_dataset_audit import main as audit_cli_main


def _write_solid_jpeg(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")


def _write_voc_xml(
    path: Path,
    *,
    width: int = 100,
    height: int = 80,
    objects: list[tuple[str, tuple[int, int, int, int]]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj_blocks = []
    for name, (xmin, ymin, xmax, ymax) in objects or []:
        obj_blocks.append(
            f"""  <object>
    <name>{name}</name>
    <bndbox>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </bndbox>
  </object>"""
        )
    xml_text = (
        f"<annotation>\n"
        f"  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>\n"
        + "\n".join(obj_blocks)
        + "\n</annotation>\n"
    )
    path.write_text(xml_text, encoding="utf-8")


def test_audit_detects_corrupt_images_within_duplicates_and_class_mismatch(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "yolo_ds"
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Train: 2 identical valid images (within-split duplicate), 1 zero-byte, 1 corrupt JPEG
    _write_solid_jpeg(ds_root / "images" / "train" / "t1.jpg", (255, 0, 0))
    (ds_root / "images" / "train" / "t1_copy.jpg").write_bytes(
        (ds_root / "images" / "train" / "t1.jpg").read_bytes()
    )
    (ds_root / "images" / "train" / "empty_img.jpg").write_bytes(b"")
    (ds_root / "images" / "train" / "corrupt_img.jpg").write_bytes(b"NOT_A_REAL_JPEG")

    for stem in ("t1", "t1_copy", "empty_img", "corrupt_img"):
        (ds_root / "labels" / "train" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )

    # Val: valid unique image
    _write_solid_jpeg(ds_root / "images" / "val" / "v1.jpg", (0, 255, 0))
    (ds_root / "labels" / "val" / "v1.txt").write_text(
        "3 0.4 0.4 0.3 0.3\n", encoding="utf-8"
    )

    # Wrong class order (swap 0 and 3)
    bad_yaml = ds_root / "data.yaml"
    bad_yaml.write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: pothole\n"
        "  1: transverse_crack\n"
        "  2: alligator_crack\n"
        "  3: longitudinal_crack\n",
        encoding="utf-8",
    )

    report = audit_yolo_dataset(bad_yaml)
    assert report.total_corrupt_images == 2
    assert report.duplicate_images_within_splits == 1
    assert report.duplicate_images_across_splits == 0
    assert report.roadguard_class_match is False
    assert len(report.class_mismatch_details) == 2

    # Fix class order and verify match
    good_yaml = ds_root / "data_valid_names.yaml"
    good_yaml.write_text(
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
    matched_report = audit_yolo_dataset(good_yaml, verify_images=False)
    assert matched_report.roadguard_class_match is True
    assert matched_report.class_mismatch_details == ()
    assert matched_report.total_corrupt_images == 0


def test_workspace_audit_missing_dataset_and_cli_outputs(tmp_path: Path) -> None:
    payload = audit_workspace_datasets(tmp_path)
    assert payload["status"] == "dataset_missing"
    assert payload["audit"] is None
    assert payload["expected_roadguard_classes"] == EXPECTED_ROADGUARD_CLASSES

    out_dir = tmp_path / "reports"
    json_path, md_path = write_dataset_audit_reports(payload, out_dir)
    assert json_path.is_file() and md_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["status"] == "dataset_missing"
    assert "data.yaml" in md_path.read_text(encoding="utf-8")

    rc = audit_cli_main(["--output-dir", str(tmp_path / "cli_out")])
    assert rc == 0
    assert (tmp_path / "cli_out" / "dataset_audit_report.json").is_file()


def test_parse_voc_xml_logs_unmapped_and_rejects_invalid_boxes(tmp_path: Path) -> None:
    xml_path = tmp_path / "sample.xml"
    _write_voc_xml(
        xml_path,
        width=200,
        height=100,
        objects=[
            ("D40", (20, 10, 60, 50)),  # valid pothole -> class 3
            ("D00", (0, 0, 100, 100)),  # valid longitudinal -> class 0
            ("D43", (10, 10, 50, 50)),  # unmapped class -> must NOT be remapped
            ("Repair", (5, 5, 25, 25)),  # unmapped class
            ("D10", (50, 10, 40, 50)),  # invalid: xmax <= xmin
            ("D20", (10, 10, 250, 90)),  # invalid: xmax > width
        ],
    )

    result = parse_voc_xml(xml_path)
    assert result.corrupt_xml is False
    assert result.invalid_boxes == 2
    assert result.unmapped_classes == {"D43": 1, "Repair": 1}
    assert len(result.boxes) == 2
    assert result.boxes[0].class_id == 3
    assert result.boxes[0].x_center == pytest.approx(40 / 200)
    assert result.boxes[0].y_center == pytest.approx(30 / 100)
    assert result.boxes[1].class_id == 0

    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<annotation><broken", encoding="utf-8")
    broken_res = parse_voc_xml(bad_xml)
    assert broken_res.corrupt_xml is True


def test_prepare_rdd2022_yolo_end_to_end_leak_free_and_audited(tmp_path: Path) -> None:
    raw_root = tmp_path / "rdd2022_raw"

    # Build 12 unique valid images across two countries, with balanced classes + edge cases
    for idx in range(6):
        jp_img = raw_root / "Japan" / "train" / "images" / f"jp_{idx:02d}.jpg"
        _write_solid_jpeg(jp_img, (idx * 35 % 250, 10, 20), size=(100, 80))
        _write_voc_xml(
            raw_root / "Japan" / "train" / "annotations" / "xmls" / f"jp_{idx:02d}.xml",
            width=100,
            height=80,
            objects=[("D40", (10, 10, 40, 40))]
            if idx % 2 == 0
            else [("D00", (15, 10, 35, 70))],
        )

    for idx in range(6):
        in_img = raw_root / "India" / "train" / "images" / f"in_{idx:02d}.jpg"
        _write_solid_jpeg(in_img, (10, idx * 40 % 250, 90), size=(100, 80))
        objs = (
            [("D10", (10, 20, 80, 40)), ("D43", (5, 5, 25, 25))]
            if idx < 3
            else [("D20", (20, 20, 70, 60))]
        )
        _write_voc_xml(
            raw_root / "India" / "train" / "annotations" / "xmls" / f"in_{idx:02d}.xml",
            width=100,
            height=80,
            objects=objs,
        )

    # Duplicate image of jp_00 under India -> must be deduplicated so zero split leakage!
    dup_img = raw_root / "India" / "train" / "images" / "dup_jp00.jpg"
    dup_img.write_bytes(
        (raw_root / "Japan" / "train" / "images" / "jp_00.jpg").read_bytes()
    )
    _write_voc_xml(
        raw_root / "India" / "train" / "annotations" / "xmls" / "dup_jp00.xml",
        width=100,
        height=80,
        objects=[("D40", (10, 10, 40, 40))],
    )

    # Corrupt image & blind test image -> both must be skipped
    (raw_root / "Japan" / "train" / "images" / "bad.jpg").write_bytes(b"corrupt")
    _write_voc_xml(
        raw_root / "Japan" / "train" / "annotations" / "xmls" / "bad.xml",
        width=100,
        height=80,
        objects=[("D00", (10, 10, 30, 30))],
    )
    _write_solid_jpeg(
        raw_root / "Japan" / "test" / "images" / "blind_test.jpg",
        (5, 5, 5),
        size=(100, 80),
    )

    yolo_out = tmp_path / "rdd2022_yolo"
    summary = prepare_rdd2022_yolo(raw_root, yolo_out, seed=42)

    assert summary["prepared_unique_images"] == 9
    assert summary["skipped"]["excluded_mixed_unmapped_images"] == 3
    assert summary["skipped"]["duplicate_sha256_images"] == 1
    assert summary["skipped"]["corrupt_images"] == 1
    assert summary["skipped"]["blind_test_images"] == 1
    assert summary["unmapped_classes_logged"] == {"D43": 3}

    audit_report = audit_yolo_dataset(summary["data_yaml_path"])
    assert audit_report.total_images == 9
    assert audit_report.roadguard_class_match is True
    assert audit_report.duplicate_images_across_splits == 0
    assert audit_report.duplicate_images_within_splits == 0
    assert audit_report.total_corrupt_images == 0
    assert len(audit_report.splits) == 3
