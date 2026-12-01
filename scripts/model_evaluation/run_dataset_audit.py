"""CLI entrypoint to run workspace or explicit YOLO dataset integrity & leakage audit (A6.2)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.model_evaluation.dataset_audit import (
    audit_workspace_datasets,
    write_dataset_audit_reports,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for dataset audit."""
    parser = argparse.ArgumentParser(
        description="RoadGuard A6.2 veri seti bütünlük ve veri sızıntısı denetimi.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Opsiyonel data.yaml yolu; verilmezse çalışma alanı veri dizinleri taranır.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "reports" / "a6-2",
        help="JSON ve Markdown denetim raporlarının yazılacağı dizin.",
    )
    parser.add_argument(
        "--no-verify-images",
        action="store_true",
        help="PIL görsel decode doğrulamasını atlar.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run dataset audit and emit JSON/Markdown report files."""
    args = parse_args(argv)
    payload = audit_workspace_datasets(
        REPO_ROOT,
        data_yaml_path=args.data,
        verify_images=not args.no_verify_images,
    )
    json_path, md_path = write_dataset_audit_reports(payload, args.output_dir)
    print(f"Status: {payload['status']}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
