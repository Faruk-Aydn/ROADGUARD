"""Generate structured JSON and readable Markdown reports for A6.1 model evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.model_evaluation.dataset_audit import DatasetAuditReport
from scripts.model_evaluation.evaluate_model import (
    ConfidenceSweepReport,
    EvaluationResult,
)
from scripts.model_evaluation.gpu_benchmark import GpuBenchmarkReport
from scripts.model_evaluation.model_inspector import ModelInspectionReport


def build_report_payload(
    *,
    model_report: ModelInspectionReport,
    dataset_audit: DatasetAuditReport | None = None,
    evaluation: EvaluationResult | None = None,
    confidence_sweep: ConfidenceSweepReport | None = None,
    gpu_benchmark: GpuBenchmarkReport | None = None,
    dataset_missing_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-serializable report payload from measured A6.1 components."""
    weaknesses: list[str] = []
    if dataset_audit is None:
        weaknesses.append(
            "Projede etiketli RDD2022 doğrulama/test veri seti henüz bulunmadığından "
            "mAP50, Precision, Recall ve Pothole F1 ölçümleri çalıştırılamamıştır."
        )
    else:
        if dataset_audit.duplicate_images_across_splits > 0:
            weaknesses.append(
                f"Veri sızıntısı tespit edildi: split'ler arasında "
                f"{dataset_audit.duplicate_images_across_splits} ortak görsel var."
            )
        if dataset_audit.imbalance_ratio and dataset_audit.imbalance_ratio >= 3.0:
            weaknesses.append(
                f"Sınıflar arasında belirgin dengesizlik mevcut "
                f"(oran={dataset_audit.imbalance_ratio}x)."
            )

    if evaluation is not None and evaluation.pothole is not None:
        if evaluation.pothole.recall < 0.70:
            weaknesses.append(
                f"Pothole recall düşük ({evaluation.pothole.recall:.3f}); "
                f"FN={evaluation.pothole.fn}."
            )
    elif model_report.runtime_config.get("confidence_threshold", 0.35) >= 0.35:
        weaknesses.append(
            "Üretim varsayılan confidence eşiği 0.35 olarak ayarlıdır; küçük veya düşük "
            "kontrastlı çukurlarda (pothole) recall düşebilir (ör. showcase görselinde "
            "pothole güven skoru 0.28 olarak ölçülmüştür)."
        )

    weaknesses.append(
        "Mevcut model YOLOv8s (11.1M parametre) olup AGPL-3.0 lisansına tabidir ve "
        "checkpoint eğitim kaynağı harici genel RDD2022 verisine dayanmaktadır (yerel asfalt "
        "koşullarına ince ayar yapılmamıştır)."
    )

    recommendations = [
        (
            "1. Etiketli RDD2022 doğrulama/test veri setini (ve yerel yol hasarı etiketlerini) "
            "`data/datasets/` altına yerleştirip `run_evaluation --data <data.yaml>` ile "
            "gerçek mAP50, Recall ve Pothole Confusion Matrix baz çizgisini çıkarın."
        ),
        (
            "2. `confidence_threshold` analiz sonuçlarına göre Pothole recall/FP dengesini en iyi "
            "veren eşiği (ör. 0.20–0.25 aralığı ile karşılaştırmalı) belirleyin."
        ),
        (
            "3. Pothole kaçırmalarını azaltmak için yerel kamera/video açılarından toplanan "
            "örneklerle A6.2'de sınıf dengeli artırma (mosaic, hard-negative mining) veya "
            "YOLOv8s fine-tuning uygulayın."
        ),
        (
            "4. RTX 3050 4 GB VRAM üzerinde gerçek zamanlı video akışı için `imgsz=640` veya "
            "daha yüksek FPS gerekiyorsa A6 karşılaştırmasında `yolov8n` / FP16 etkisini ölçün."
        ),
    ]

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_inspection": asdict(model_report),
        "dataset_audit": asdict(dataset_audit) if dataset_audit else None,
        "dataset_missing_reason": dataset_missing_reason,
        "evaluation": asdict(evaluation) if evaluation else None,
        "confidence_sweep": asdict(confidence_sweep) if confidence_sweep else None,
        "gpu_benchmark": asdict(gpu_benchmark) if gpu_benchmark else None,
        "identified_weaknesses": weaknesses,
        "improvement_recommendations": recommendations,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a clean Turkish Markdown report from `build_report_payload` output."""
    m = payload["model_inspection"]
    lines: list[str] = [
        "# RoadGuard — A6.1 Model Performans Analizi ve Değerlendirme Raporu",
        "",
        f"**Oluşturulma Zamanı (UTC):** `{payload['generated_at_utc']}`",
        "",
        "---",
        "",
        "## 1. Model Bilgileri",
        "",
        f"- **Ağırlık Dosyası:** `{m['weights_path']}`",
        f"- **Model Kaynağı:** `{m['model_source_id']}`",
        f"- **Dosya Boyutu / SHA256:** `{m['file_size_mb']} MB` / `{m['sha256']}`",
        f"- **Mimari / Parametre:** `{m['architecture']}` (`{m['parameter_count']}` parametre, `{m['layer_count']}` katman)",
        f"- **Sınıf Sıralaması (`model.names`):** `{m['class_names']}` (YAML uyumu: `{m['classes_match_config']}`)",
        (
            f"- **Üretim Giriş / NMS / Eşik Ayarları:** `imgsz={m['runtime_config'].get('imgsz')}`, "
            f"`conf={m['runtime_config'].get('confidence_threshold')}`, "
            f"`iou={m['runtime_config'].get('iou_threshold')}`, "
            f"`device={m['runtime_config'].get('device')}` (çözümlenen: `{m['resolved_runtime_device']}`)"
        ),
        f"- **Checkpoint Eğitim Kaynağı:** `train_args={m['train_args_summary']}`",
        f"- **Lisans Notu:** {m['commercial_license_notes']}",
        "",
    ]

    lines.extend(["## 2. Veri Seti Bilgileri", ""])
    audit = payload.get("dataset_audit")
    if audit is None:
        reason = payload.get("dataset_missing_reason") or (
            "Projede etiketli RDD2022 veri seti bulunamadığı için veri denetimi ve mAP/Recall "
            "hesaplaması çalıştırılmadı (sahte metrik üretilmedi)."
        )
        lines.extend(
            [
                "> [!WARNING]",
                f"> {reason}",
                "",
                (
                    "- **Önerilen Yapı:** Veri sızıntısını önlemek amacıyla `data/datasets/rdd2022/` "
                    "altında bağımsız `train/`, `val/` ve `test/` dizinleri oluşturulmalı ve her "
                    "bölümleme öncesi `dataset_audit.py` SHA256 çakışma taraması çalıştırılmalıdır."
                ),
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- **YAML Yolu:** `{audit['data_yaml_path']}`",
                f"- **Toplam Görsel / BBox:** `{audit['total_images']}` görsel / `{audit['total_boxes']}` kutu",
                f"- **Sınıf Dengesizlik Oranı (max/min):** `{audit['imbalance_ratio']}`",
                f"- **Pothole Kutu Oranı:** `{audit['pothole_box_share']}`",
                f"- **Splitler Arası Veri Sızıntısı (SHA256):** `{audit['duplicate_images_across_splits']}`",
                "",
                "| Split | Görsel | Eksik Etiket | Boş Etiket | Bozuk Satır | Toplam BBox |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sp in audit["splits"]:
            lines.append(
                f"| `{sp['split']}` | {sp['image_count']} | {sp['missing_label_files']} | "
                f"{sp['empty_label_files']} | {sp['corrupt_label_lines']} | {sp['total_boxes']} |"
            )
        lines.append("")

    ev = payload.get("evaluation")
    lines.extend(["## 3. Genel ve Sınıf Bazlı Metrikler", ""])
    if ev is None:
        lines.extend(
            [
                (
                    "Etiketli `val`/`test` veri seti sağlanmadığı için Precision, Recall, mAP50, "
                    "mAP50-95, Confusion Matrix ve PR Curve henüz üretilmemiştir."
                ),
                "",
                "## 4. Pothole Özel Değerlendirmesi",
                "",
                "Etiketli doğrulama verisi olmadan Pothole Precision/Recall/FP/FN raporu üretilmez.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- **Split / Ayarlar:** `{ev['split']}` (`imgsz={ev['imgsz']}`, `conf={ev['conf']}`, `iou={ev['iou']}`, `device={ev['device']}`)",
                f"- **Genel Precision / Recall:** `{ev['precision']}` / `{ev['recall']}`",
                f"- **mAP50 / mAP50-95:** `{ev['map50']}` / `{ev['map50_95']}`",
                f"- **Toplam TP / FP / FN:** `{ev['total_tp']}` / `{ev['total_fp']}` / `{ev['total_fn']}`",
                "",
                "| Sınıf ID | Sınıf Adı | Precision | Recall | AP50 | AP50-95 | TP | FP | FN |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cls in ev["per_class"]:
            lines.append(
                f"| {cls['class_id']} | `{cls['class_name']}` | {cls['precision']} | "
                f"{cls['recall']} | {cls['ap50']} | {cls['ap50_95']} | {cls['tp']} | "
                f"{cls['fp']} | {cls['fn']} |"
            )
        lines.extend(["", "## 4. Pothole Özel Değerlendirmesi", ""])
        ph = ev.get("pothole")
        if ph:
            lines.extend(
                [
                    f"- **Precision / Recall:** `{ph['precision']}` / `{ph['recall']}`",
                    f"- **AP50 / AP50-95:** `{ph['ap50']}` / `{ph['ap50_95']}`",
                    f"- **TP / FP / FN:** `{ph['tp']}` / `{ph['fp']}` / `{ph['fn']}`",
                    "",
                ]
            )

    sweep = payload.get("confidence_sweep")
    lines.extend(["## 5. Confidence Threshold Karşılaştırması", ""])
    if sweep is None:
        lines.extend(
            [
                (
                    "Hedef eşikler (`0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50`) için karşılaştırma "
                    "etiketli veri seti sağlandığında çalıştırılacaktır."
                ),
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"NMS `iou={sweep['iou']}`, `imgsz={sweep['imgsz']}`, `split={sweep['split']}`:",
                "",
                "| Conf | Precision | Recall | mAP50 | FP | FN | Pothole P | Pothole R | Pothole FP | Pothole FN |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pt in sweep["points"]:
            lines.append(
                f"| {pt['conf']:.2f} | {pt['precision']} | {pt['recall']} | {pt['map50']} | "
                f"{pt['fp']} | {pt['fn']} | {pt['pothole_precision']} | {pt['pothole_recall']} | "
                f"{pt['pothole_fp']} | {pt['pothole_fn']} |"
            )
        lines.append("")

    gpu = payload.get("gpu_benchmark")
    lines.extend(["## 6. RTX 3050 GPU Performans Testi", ""])
    if gpu is None:
        lines.extend(["GPU benchmark atlandı (`--skip-gpu`).", ""])
    else:
        lines.extend(
            [
                f"- **Cihaz / GPU:** `{gpu['device']}` (`{gpu['gpu_name']}`, toplam VRAM: `{gpu['total_vram_mb']} MB`)",
                f"- **Model Yükleme Süresi:** `{gpu['model_load_ms']} ms`",
                f"- **Test Görseli / Eşik:** `{gpu['image_source']}` (`conf={gpu['conf']}`, `iou={gpu['iou']}`)",
                "",
                "| `imgsz` | Soğuk İlk Kare (ms) | Ort. Süre (ms) | p50 (ms) | p95 (ms) | Sürekli FPS | Peak VRAM (MB) |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for b in gpu["benchmarks"]:
            if b.get("oom_error"):
                lines.append(
                    f"| {b['imgsz']} | OOM | OOM | OOM | OOM | OOM | {b['oom_error']} |"
                )
            else:
                lines.append(
                    f"| {b['imgsz']} | {b['cold_first_inference_ms']} | {b['avg_inference_ms']} | "
                    f"{b['p50_inference_ms']} | {b['p95_inference_ms']} | "
                    f"{b['steady_state_fps']} | {b['peak_vram_mb']} |"
                )
        lines.append("")

    lines.extend(["## 7. Tespit Edilen Zayıflıklar", ""])
    for item in payload["identified_weaknesses"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 8. Önerilen İyileştirme Yöntemleri", ""])
    for rec in payload["improvement_recommendations"]:
        lines.append(f"- {rec}")

    lines.append("")
    return "\n".join(lines)


def write_evaluation_reports(
    output_dir: Path | str,
    payload: dict[str, Any],
) -> tuple[Path, Path]:
    """Write `evaluation_report.json` and `evaluation_report.md` into `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "evaluation_report.json"
    md_path = out / "evaluation_report.md"

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return json_path, md_path
