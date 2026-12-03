"""Generate A6.2.1 split integrity JSON and Markdown reports without fabricating missing data."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.model_evaluation.dataset_audit import (
    DEFAULT_PHASH_THRESHOLD,
    EXPECTED_ROADGUARD_CLASSES,
    audit_workspace_datasets,
)
from scripts.model_evaluation.prepare_rdd2022 import (
    RDD2022_TO_ROADGUARD_MAP,
    VALID_UNMAPPED_POLICIES,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_split_integrity_payload(
    repo_root: Path | str,
    *,
    data_yaml_path: Path | str | None = None,
    summary_json_path: Path | str | None = None,
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    enable_phash: bool = True,
) -> dict[str, Any]:
    """Build structured A6.2.1 split integrity payload from workspace or explicit dataset."""
    root = Path(repo_root).resolve()
    audit_payload = audit_workspace_datasets(
        root,
        data_yaml_path=data_yaml_path,
        verify_images=True,
        phash_threshold=phash_threshold,
        enable_phash=enable_phash,
    )

    prep_summary: dict[str, Any] | None = None
    if summary_json_path is not None and Path(summary_json_path).is_file():
        prep_summary = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
    elif data_yaml_path is not None:
        candidate = Path(data_yaml_path).resolve().parent / "preparation_summary.json"
        if candidate.is_file():
            prep_summary = json.loads(candidate.read_text(encoding="utf-8"))
    elif audit_payload.get("found_data_yamls"):
        candidate = (
            Path(audit_payload["found_data_yamls"][0]).parent
            / "preparation_summary.json"
        )
        if candidate.is_file():
            prep_summary = json.loads(candidate.read_text(encoding="utf-8"))

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "A6.2.1",
        "status": audit_payload["status"],
        "split_naming": {
            "train": "Model ağırlık eğitimi (%70)",
            "validation": "Hiperparametre ve confidence eşiği seçimi (%15)",
            "internal_test": "Kamuya açık etiketli train havuzundan ayrılmış iç test (%15); resmî RDD2022 test kümesi DEĞİLDİR.",
        },
        "integrity_controls": {
            "sha256_exact_dedup": True,
            "perceptual_hash": {
                "algorithm": "dhash_64",
                "enabled": enable_phash,
                "hamming_threshold": phash_threshold,
                "auto_delete": False,
                "policy": "Benzer görseller otomatik silinmez; manuel inceleme adayı olarak raporlanır.",
            },
            "capture_group_isolation": {
                "supported_sources": [
                    "xml_metadata",
                    "subdirectory",
                    "filename_prefix",
                ],
                "fallback_when_absent": "Tekil SHA256 birim bölünmesi + SHA256/dHash sızıntı raporu.",
            },
            "unmapped_class_policy": {
                "default": "exclude",
                "supported_modes": sorted(VALID_UNMAPPED_POLICIES),
                "mapping": RDD2022_TO_ROADGUARD_MAP,
                "target_classes": EXPECTED_ROADGUARD_CLASSES,
            },
        },
        "dataset_audit": audit_payload.get("audit"),
        "checked_directories": audit_payload.get("checked_directories", []),
        "notes": audit_payload.get("notes", []),
        "preparation_summary": prep_summary,
    }


def render_split_integrity_markdown(payload: dict[str, Any]) -> str:
    """Render readable Turkish A6.2.1 split integrity Markdown report."""
    phash_info = payload["integrity_controls"]["perceptual_hash"]
    lines: list[str] = [
        "# RoadGuard — A6.2.1 Veri Seti Dönüştürücü ve Split Güvenilirliği Raporu",
        "",
        f"**Oluşturulma Zamanı (UTC):** `{payload['generated_at_utc']}`",
        f"**Veri Seti Durumu:** `{payload['status']}`",
        "",
        "## 1. Split Adlandırma ve İzolasyon Sözleşmesi",
        "",
        "- **`train` (%70):** Yalnızca model eğitimi için kullanılır.",
        "- **`validation` (%15):** Epoch seçimi, model karşılaştırması (`yolov8s` vs `yolov8n`) ve `confidence_threshold` ayarı için kullanılır.",
        "- **`internal_test` (%15):** Etiketli RDD2022 `train` havuzundan SHA256/grup izolasyonu ile ayrılan iç test kümesidir (`data.yaml` içinde `test: images/internal_test`). Resmî RDD2022 kör `test/` kümesi **değildir** ve eğitim/hiperparametre optimizasyonunda kullanılmaz.",
        "",
        "## 2. Veri Sızıntısı ve Grup Kontrolü Mekanizmaları",
        "",
        "- **SHA256 (Kesin Kopya):** Tam bayt eşleşmeleri hazırlıkta tekilleştirilir ve denetimde `duplicate_images_across_splits` / `duplicate_images_within_splits` olarak raporlanır.",
        f"- **Perceptual Hash (`{phash_info['algorithm']}`):** Farklı çözünürlük veya JPEG sıkıştırmasına sahip benzer kareleri yakalamak için Hamming mesafesi `<= {phash_info['hamming_threshold']}` eşiğiyle taranır (`etkin: {phash_info['enabled']}`). **Otomatik silme yapılmaz (`auto_delete: {phash_info['auto_delete']}`)**; yalnızca manuel inceleme adayı olarak raporlanır.",
        "- **Çekim Grubu / Sekans İzolasyonu:** `prepare_rdd2022.py` sırasıyla XML etiketlerini (`<group>`, `<sequence>`, `<video_id>`, `<trip_id>`), alt dizin yapısını ve `seq/video/trip/clip` dosya ön eklerini kontrol eder. Grup bulunursa tüm grup atomik olarak tek split'e atanır; grup bilgisi yoksa raporda açıkça belirtilir.",
        "- **Çok Etiketli Katmanlaştırma (Stratification):** Bir görsel/grup birden fazla hasar sınıfı içerdiğinde en nadir sınıfa öncelik verilir (`pothole > alligator_crack > transverse_crack > longitudinal_crack`). Her split sonundaki gerçek kutu dağılımı `stratification_diagnostics` alanında hedef oran sapmalarıyla ölçülür.",
        "",
    ]

    audit = payload.get("dataset_audit")
    prep = payload.get("preparation_summary")

    if audit is None:
        lines.extend(
            [
                "## 3. Gerçek Veri Seti Ölçüm Sonuçları",
                "",
                "> [!WARNING]",
                "> Depoda indirilmiş/hazırlanmış RDD2022 (`data.yaml`) bulunmadığı için bu raporda gerçek görsel, kutu, ülke, SHA256 veya dHash sayısı üretilmemiştir.",
                "",
            ]
        )
        for note in payload.get("notes", []):
            lines.append(f"- {note}")
    else:
        lines.extend(
            [
                "## 3. Gerçek Veri Seti Ölçüm Sonuçları",
                "",
                f"- **YAML:** `{audit['data_yaml_path']}`",
                f"- **Toplam Görsel / BBox:** `{audit['total_images']}` / `{audit['total_boxes']}`",
                f"- **Bozuk Görsel:** `{audit.get('total_corrupt_images', 0)}`",
                f"- **SHA256 Split İçi / Split Arası Kesin Kopya:** `{audit.get('duplicate_images_within_splits', 0)}` / `{audit['duplicate_images_across_splits']}`",
                f"- **dHash Benzerlik Adayı (Manuel İnceleme):** `{audit.get('near_duplicate_candidates_across_splits', 0)}` (eşik <= `{audit.get('phash_threshold', phash_info['hamming_threshold'])}`)",
                f"- **RoadGuard Sınıf Uyumu:** `{audit.get('roadguard_class_match', False)}`",
                "",
                "| Split | Görsel | Boş Etiket | Bozuk Görsel | Bozuk Satır | Toplam BBox |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sp in audit.get("splits", []):
            lines.append(
                f"| {sp['split']} | {sp['image_count']} | {sp['empty_label_files']} | "
                f"{sp.get('corrupt_images', 0)} | {sp['corrupt_label_lines']} | {sp['total_boxes']} |"
            )

        candidates = audit.get("near_duplicate_candidates") or []
        if candidates:
            lines.extend(
                [
                    "",
                    "### Perceptual Hash (dHash) Benzerlik Adayları",
                    "",
                    "| Split A | Görsel A | Split B | Görsel B | Hamming Mesafesi |",
                    "|---|---|---|---|---:|",
                ]
            )
            for cand in candidates:
                lines.append(
                    f"| {cand['split_a']} | `{Path(cand['path_a']).name}` | "
                    f"{cand['split_b']} | `{Path(cand['path_b']).name}` | {cand['hamming_distance']} |"
                )

    if prep is not None:
        grp = prep.get("group_splitting", {})
        strat = prep.get("stratification_diagnostics", {})
        lines.extend(
            [
                "",
                "## 4. Hazırlık Özeti (`preparation_summary.json`)",
                "",
                f"- **Eşlenmeyen Sınıf Politikası:** `{prep.get('unmapped_policy')}`",
                f"- **Grup Metaverisi Tespiti:** `{grp.get('group_metadata_detected')}` — {grp.get('note')}",
                f"- **Split Arası Grup İhlali:** `{grp.get('cross_split_group_violations')}`",
                f"- **Maks. Katmanlaştırma Oran Sapması:** `{strat.get('max_observed_deviation')}`",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def write_split_integrity_reports(
    payload: dict[str, Any],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write `split_integrity_report.json` and `split_integrity_report.md`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "split_integrity_report.json"
    md_path = out_dir / "split_integrity_report.md"

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_split_integrity_markdown(payload), encoding="utf-8")
    return json_path, md_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for A6.2.1 split integrity reporting."""
    parser = argparse.ArgumentParser(
        description="RoadGuard A6.2.1 split güvenilirliği raporu oluşturucu.",
    )
    parser.add_argument(
        "--data", type=Path, default=None, help="Opsiyonel data.yaml yolu."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Opsiyonel preparation_summary.json yolu.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "reports" / "a6-2-1",
        help="Raporların yazılacağı dizin.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=DEFAULT_PHASH_THRESHOLD,
        help=f"dHash Hamming mesafe eşiği (varsayılan: {DEFAULT_PHASH_THRESHOLD}).",
    )
    parser.add_argument(
        "--no-phash", action="store_true", help="dHash taramasını kapatır."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate split integrity JSON/Markdown reports."""
    args = parse_args(argv)
    payload = build_split_integrity_payload(
        REPO_ROOT,
        data_yaml_path=args.data,
        summary_json_path=args.summary,
        phash_threshold=args.phash_threshold,
        enable_phash=not args.no_phash,
    )
    json_path, md_path = write_split_integrity_reports(payload, args.output_dir)
    print(f"Status: {payload['status']}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
