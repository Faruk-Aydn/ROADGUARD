"""Unit tests for scripts/model_evaluation (inspection, dataset audit, evaluation, reporting)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.model_evaluation.dataset_audit import audit_yolo_dataset
from scripts.model_evaluation.evaluate_model import (
    DEFAULT_CONF_THRESHOLDS,
    evaluate_labeled_dataset,
    extract_confusion_counts,
    run_confidence_sweep,
)
from scripts.model_evaluation.gpu_benchmark import (
    GpuBenchmarkReport,
    ImageSizeBenchmark,
)
from scripts.model_evaluation.model_inspector import (
    DEFAULT_CLASSES_CONFIG,
    DEFAULT_WEIGHTS_PATH,
    inspect_model,
)
from scripts.model_evaluation.report_generator import (
    build_report_payload,
    write_evaluation_reports,
)
from scripts.model_evaluation.run_evaluation import main as eval_main


def _create_yolo_dataset(root: Path, *, include_leak: bool = False) -> Path:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Train images: img1 (pothole + crack), img2 (empty label), img3 (corrupt line)
    (root / "images" / "train" / "img1.jpg").write_bytes(b"IMG1-UNIQUE-BYTES")
    (root / "labels" / "train" / "img1.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n3 0.3 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (root / "images" / "train" / "img2.jpg").write_bytes(b"IMG2-UNIQUE-BYTES")
    (root / "labels" / "train" / "img2.txt").write_text("", encoding="utf-8")
    (root / "images" / "train" / "img3.jpg").write_bytes(b"IMG3-UNIQUE-BYTES")
    (root / "labels" / "train" / "img3.txt").write_text(
        "9 0.5 0.5 0.2 0.2\n0 1.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    # Val image: val1 (pothole), optional leaked copy of img1, and val_missing_label
    val1_bytes = b"IMG1-UNIQUE-BYTES" if include_leak else b"VAL1-UNIQUE-BYTES"
    (root / "images" / "val" / "val1.jpg").write_bytes(val1_bytes)
    (root / "labels" / "val" / "val1.txt").write_text(
        "3 0.5 0.5 0.25 0.25\n3 0.2 0.2 0.15 0.15\n",
        encoding="utf-8",
    )
    (root / "images" / "val" / "val_no_lbl.jpg").write_bytes(b"VAL-NOLBL-BYTES")

    yaml_path = root / "data.yaml"
    yaml_path.write_text(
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
    return yaml_path


@pytest.mark.hardware
def test_inspect_real_model_and_missing_weights(tmp_path: Path) -> None:
    assert DEFAULT_WEIGHTS_PATH.is_file()
    report = inspect_model(DEFAULT_WEIGHTS_PATH, DEFAULT_CLASSES_CONFIG)

    assert report.weights_exists is True
    assert report.architecture == "DetectionModel"
    assert report.parameter_count == 11_137_148
    assert report.classes_match_config is True
    assert report.class_names == {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
        3: "pothole",
    }
    assert report.runtime_config["confidence_threshold"] == 0.35
    assert "AGPL-3.0" in report.commercial_license_notes

    missing_report = inspect_model(tmp_path / "missing.pt", DEFAULT_CLASSES_CONFIG)
    assert missing_report.weights_exists is False
    assert missing_report.parameter_count is None


def test_dataset_audit_counts_corrupt_labels_and_detects_leakage(
    tmp_path: Path,
) -> None:
    yaml_path = _create_yolo_dataset(tmp_path / "ds_leak", include_leak=True)
    report = audit_yolo_dataset(yaml_path)

    assert report.total_images == 5
    assert report.total_boxes == 4
    assert report.duplicate_images_across_splits == 1
    assert report.leaked_pairs == ("train<->val: 1 ortak görsel",)
    assert report.pothole_box_share == 0.75
    assert report.imbalance_ratio == 3.0

    train_stats = next(s for s in report.splits if s.split == "train")
    val_stats = next(s for s in report.splits if s.split == "val")
    assert train_stats.empty_label_files == 1
    assert train_stats.corrupt_label_lines == 2
    assert val_stats.missing_label_files == 1

    with pytest.raises(FileNotFoundError):
        audit_yolo_dataset(tmp_path / "missing_data.yaml")


def test_extract_confusion_counts_and_confidence_sweep(tmp_path: Path) -> None:
    # 4 classes + background (5x5), Ultralytics: rows=pred, cols=gt
    mat = np.array(
        [
            [10, 1, 0, 0, 2],  # class 0 pred: TP=10, FP=3
            [0, 8, 0, 1, 1],  # class 1 pred: TP=8, FP=2
            [0, 0, 5, 0, 0],  # class 2 pred: TP=5, FP=0
            [0, 0, 0, 6, 4],  # class 3 (pothole) pred: TP=6, FP=4
            [1, 2, 1, 5, 0],  # missed GT -> background: FN(3)=5+1=6
        ],
        dtype=np.int64,
    )
    names = {
        0: "longitudinal_crack",
        1: "transverse_crack",
        2: "alligator_crack",
        3: "pothole",
    }
    counts = extract_confusion_counts(mat, names)
    assert counts[0] == (10, 3, 1)
    assert counts[3] == (6, 4, 6)

    yaml_path = _create_yolo_dataset(tmp_path / "ds_eval", include_leak=False)
    fake_weights = tmp_path / "fake.pt"
    fake_weights.write_bytes(b"pt")

    @dataclass
    class _FakeBox:
        mp: float
        mr: float
        map50: float
        map: float

        def class_result(self, idx: int) -> tuple[float, float, float, float]:
            base = self.mp - idx * 0.02
            return (
                max(0.0, base),
                max(0.0, self.mr - idx * 0.03),
                self.map50,
                self.map,
            )

    class _FakeYoloValModel:
        def __init__(self) -> None:
            self.names = names
            self.val_calls: list[float] = []

        def val(self, **kwargs: object) -> SimpleNamespace:
            conf = float(kwargs["conf"])  # type: ignore[arg-type]
            self.val_calls.append(conf)
            save_dir = None
            if kwargs.get("project"):
                save_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
                save_dir.mkdir(parents=True, exist_ok=True)
                (save_dir / "confusion_matrix.png").write_bytes(b"png")
                (save_dir / "BoxPR_curve.png").write_bytes(b"png")
            return SimpleNamespace(
                names=names,
                box=_FakeBox(
                    mp=0.5 + conf * 0.4, mr=0.8 - conf * 0.5, map50=0.65, map=0.35
                ),
                confusion_matrix=SimpleNamespace(matrix=mat),
                save_dir=save_dir,
            )

    fake_model = _FakeYoloValModel()
    ev = evaluate_labeled_dataset(
        fake_weights,
        yaml_path,
        split="val",
        conf=0.25,
        device="cpu",
        output_dir=tmp_path / "plots",
        model_loader=lambda _p: fake_model,
    )
    assert ev.pothole is not None
    assert ev.pothole.class_name == "pothole"
    assert ev.pothole.tp == 6 and ev.pothole.fp == 4 and ev.pothole.fn == 6
    assert ev.confusion_matrix_path is not None
    assert ev.pr_curve_path is not None

    sweep = run_confidence_sweep(
        fake_weights,
        yaml_path,
        thresholds=DEFAULT_CONF_THRESHOLDS,
        split="val",
        device="cpu",
        model_loader=lambda _p: fake_model,
    )
    assert [pt.conf for pt in sweep.points] == list(DEFAULT_CONF_THRESHOLDS)
    assert sweep.points[0].pothole_recall is not None

    # Unlabeled split must raise ValueError
    empty_root = tmp_path / "empty_ds"
    (empty_root / "images" / "val").mkdir(parents=True)
    empty_yaml = empty_root / "data.yaml"
    empty_yaml.write_text(
        "path: .\nval: images/val\nnames: ['longitudinal_crack', 'transverse_crack', "
        "'alligator_crack', 'pothole']\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="etiketli veri"):
        evaluate_labeled_dataset(
            fake_weights,
            empty_yaml,
            split="val",
            device="cpu",
            model_loader=lambda _p: fake_model,
        )


@pytest.mark.hardware
def test_report_generation_and_cli_without_dataset_produces_no_fake_metrics(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "report_out"
    code = eval_main(["--skip-gpu", "--output-dir", str(out_dir)])
    assert code == 0

    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dataset_audit"] is None
    assert payload["evaluation"] is None
    assert payload["confidence_sweep"] is None
    assert payload["model_inspection"]["parameter_count"] == 11_137_148

    md_text = md_path.read_text(encoding="utf-8")
    assert "Veri Seti Bilgileri" in md_text
    assert "Pothole Özel Değerlendirmesi" in md_text
    assert "Etiketli `val`/`test` veri seti sağlanmadığı için" in md_text

    # Also verify report formatting when GPU benchmark data is attached
    gpu_sample = GpuBenchmarkReport(
        weights_path=str(DEFAULT_WEIGHTS_PATH),
        device="cuda:0",
        gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
        total_vram_mb=4096.0,
        model_load_ms=420.5,
        conf=0.35,
        iou=0.45,
        image_source="rdd2022_showcase.jpg",
        benchmarks=(
            ImageSizeBenchmark(
                imgsz=640,
                warmup_runs=10,
                measured_runs=50,
                cold_first_inference_ms=120.0,
                avg_inference_ms=11.5,
                min_inference_ms=10.1,
                max_inference_ms=15.0,
                p50_inference_ms=11.2,
                p95_inference_ms=13.8,
                steady_state_fps=86.96,
                allocated_vram_mb=65.0,
                peak_vram_mb=140.0,
            ),
        ),
    )
    payload_with_gpu = build_report_payload(
        model_report=inspect_model(DEFAULT_WEIGHTS_PATH, DEFAULT_CLASSES_CONFIG),
        gpu_benchmark=gpu_sample,
    )
    j2, m2 = write_evaluation_reports(tmp_path / "out2", payload_with_gpu)
    assert "RTX 3050" in m2.read_text(encoding="utf-8")
    assert (
        json.loads(j2.read_text(encoding="utf-8"))["gpu_benchmark"]["benchmarks"][0][
            "imgsz"
        ]
        == 640
    )
