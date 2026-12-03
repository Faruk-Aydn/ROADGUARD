"""CLI runner for RoadGuard A6.1 model inspection, evaluation, and RTX 3050 benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from scripts.model_evaluation.dataset_audit import audit_yolo_dataset
from scripts.model_evaluation.evaluate_model import (
    DEFAULT_CONF_THRESHOLDS,
    evaluate_labeled_dataset,
    run_confidence_sweep,
)
from scripts.model_evaluation.gpu_benchmark import run_gpu_benchmark
from scripts.model_evaluation.model_inspector import (
    DEFAULT_CLASSES_CONFIG,
    DEFAULT_WEIGHTS_PATH,
    REPO_ROOT,
    inspect_model,
)
from scripts.model_evaluation.report_generator import (
    build_report_payload,
    write_evaluation_reports,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "reports" / "a6-1"
DEFAULT_BENCHMARK_IMAGE = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.model_evaluation.run_evaluation",
        description="RoadGuard YOLO model değerlendirme ve RTX 3050 benchmark aracı.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help=f"Model ağırlığı (.pt). Varsayılan: {DEFAULT_WEIGHTS_PATH}",
    )
    parser.add_argument(
        "--classes-config",
        type=Path,
        default=DEFAULT_CLASSES_CONFIG,
        help=f"Sınıf eşleştirme YAML dosyası. Varsayılan: {DEFAULT_CLASSES_CONFIG}",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Etiketli RDD2022 YOLO data.yaml yolu (opsiyonel; verilmezse mAP/Recall atlanır).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "test"),
        help="Değerlendirilecek etiketli bölüm. Varsayılan: val",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Çalışma cihazı ('auto', 'cuda', 'cpu'). Varsayılan: auto",
    )
    parser.add_argument(
        "--imgsz-list",
        type=int,
        nargs="+",
        default=[416, 640, 800, 960],
        help="GPU benchmark için test edilecek giriş boyutları.",
    )
    parser.add_argument(
        "--warmup", type=int, default=10, help="GPU ısınma tekrar sayısı."
    )
    parser.add_argument("--runs", type=int, default=50, help="GPU ölçüm tekrar sayısı.")
    parser.add_argument(
        "--skip-gpu", action="store_true", help="GPU benchmark aşamasını atla."
    )
    parser.add_argument(
        "--benchmark-image",
        type=Path,
        default=DEFAULT_BENCHMARK_IMAGE if DEFAULT_BENCHMARK_IMAGE.is_file() else None,
        help="GPU benchmark için örnek görsel yolu.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"JSON/Markdown rapor çıktı dizini. Varsayılan: {DEFAULT_OUTPUT_DIR}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    model_report = inspect_model(args.weights, args.classes_config)

    dataset_audit = None
    evaluation = None
    confidence_sweep = None
    missing_reason: str | None = None

    if args.data is not None:
        dataset_audit = audit_yolo_dataset(args.data)
        evaluation = evaluate_labeled_dataset(
            args.weights,
            args.data,
            split=args.split,
            device=args.device,
            output_dir=args.output_dir,
        )
        confidence_sweep = run_confidence_sweep(
            args.weights,
            args.data,
            thresholds=DEFAULT_CONF_THRESHOLDS,
            split=args.split,
            device=args.device,
        )
    else:
        missing_reason = (
            "Depoda etiketli RDD2022 data.yaml bulunmadı (--data verilmedi). "
            "Veri seti sağlandığında mAP50, Precision, Recall, Confusion Matrix ve "
            "confidence threshold taraması otomatik olarak hesaplanacaktır."
        )

    gpu_report = None
    if not args.skip_gpu:
        gpu_report = run_gpu_benchmark(
            args.weights,
            image_path=args.benchmark_image,
            imgsz_list=tuple(args.imgsz_list),
            warmup_runs=args.warmup,
            measured_runs=args.runs,
            device=args.device,
        )

    payload = build_report_payload(
        model_report=model_report,
        dataset_audit=dataset_audit,
        evaluation=evaluation,
        confidence_sweep=confidence_sweep,
        gpu_benchmark=gpu_report,
        dataset_missing_reason=missing_reason,
    )
    json_path, md_path = write_evaluation_reports(args.output_dir, payload)
    print(f"JSON_REPORT: {json_path}")
    print(f"MARKDOWN_REPORT: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
