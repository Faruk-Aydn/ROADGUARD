"""Compare candidate models and class-wise fusions on the val split (same A6.3 protocol).

Per-class AP is computed independently per class on the same images, so a fusion that takes
each class from exactly one member has exactly that member's per-class metrics; its mAP is
the mean over classes. No extra inference run is needed for a fusion row.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CRACKS = CLASSES[:3]
REGIMES = {"standard": "conf=0.001", "production": "conf=0.35"}


def _per_class(block: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {row["class_name"]: row for row in block["per_class"]}


def load_candidate(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Normalize the three JSON layouts we produce into {regime: {class: metrics}}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "regimes" in data:  # run_val_compare.py
        return {r: _per_class(data["regimes"][r]) for r in REGIMES}
    if "original_baseline" in data:  # A6.3 baseline_metrics.json
        base = data["original_baseline"]
        return {
            "standard": _per_class(base["validation_standard"]),
            "production": _per_class(base["validation_production_conf_035"]),
        }
    if "val_standard_conf_0001" in data:  # E1 metrics
        return {
            "standard": _per_class(data["val_standard_conf_0001"]),
            "production": _per_class(data["val_production_conf_035"]),
        }
    raise ValueError(f"Unrecognized metrics layout: {path}")


def fuse(
    members: dict[str, dict[str, dict[str, dict[str, float]]]],
    assignment: dict[str, str],
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        regime: {cls: members[assignment[cls]][regime][cls] for cls in CLASSES}
        for regime in REGIMES
    }


def summarize(per_regime: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for regime, per_class in per_regime.items():
        out[regime] = {
            "map50": round(
                sum(per_class[c]["ap50"] for c in CLASSES) / len(CLASSES), 4
            ),
            "map50_95": round(
                sum(per_class[c]["ap50_95"] for c in CLASSES) / len(CLASSES), 4
            ),
            "per_class": {
                c: {
                    k: per_class[c][k]
                    for k in ("ap50", "ap50_95", "precision", "recall")
                }
                for c in CLASSES
            },
        }
    return out


def crack_drop(candidate: dict[str, Any], baseline: dict[str, Any]) -> float:
    """Largest standard-regime AP@50 loss on a crack class versus the baseline."""
    return round(
        max(
            baseline["standard"]["per_class"][c]["ap50"]
            - candidate["standard"]["per_class"][c]["ap50"]
            for c in CRACKS
        ),
        4,
    )


def render_markdown(rows: dict[str, dict[str, Any]], baseline_key: str) -> str:
    base = rows[baseline_key]
    lines = [
        (
            "| Aday | mAP@50 | mAP@50-95 | Boyuna AP50 | Enine AP50 | Timsah AP50 | Çukur AP50 | "
            "Çukur P/R @0.35 | Max çatlak kaybı |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name, s in rows.items():
        std = s["standard"]["per_class"]
        prod = s["production"]["per_class"]["pothole"]
        lines.append(
            f"| {name} | {s['standard']['map50']:.4f} | {s['standard']['map50_95']:.4f} | "
            + " | ".join(f"{std[c]['ap50']:.4f}" for c in CLASSES)
            + f" | {prod['precision']:.3f} / {prod['recall']:.3f} | {crack_drop(s, base):+.4f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="name=path/to/metrics.json (repeatable); first one is the baseline",
    )
    parser.add_argument(
        "--fusion",
        action="append",
        default=[],
        help="name=crack_member,pothole_member (repeatable)",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)

    raw: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for item in args.candidate:
        name, path = item.split("=", 1)
        raw[name] = load_candidate(Path(path))
    # Single-class specialists (e.g. pothole-only) are only meaningful as fusion members.
    rows = {
        name: summarize(data)
        for name, data in raw.items()
        if all(c in data["standard"] for c in CLASSES)
    }
    for item in args.fusion:
        name, spec = item.split("=", 1)
        crack_member, pothole_member = spec.split(",")
        assignment = {c: crack_member for c in CRACKS} | {"pothole": pothole_member}
        rows[name] = summarize(fuse(raw, assignment))

    baseline_key = next(iter(raw))
    print(render_markdown(rows, baseline_key))
    if args.output_json:
        args.output_json.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), "utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
