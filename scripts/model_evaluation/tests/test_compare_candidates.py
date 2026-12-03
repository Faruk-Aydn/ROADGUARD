"""Fusion rows must reuse each member's per-class metrics."""

import json
from pathlib import Path

from scripts.model_evaluation import compare_candidates as cc


def _metrics(path: Path, ap: dict[str, float]) -> Path:
    rows = [
        {"class_name": c, "ap50": v, "ap50_95": v / 2, "precision": 0.5, "recall": 0.4}
        for c, v in ap.items()
    ]
    path.write_text(
        json.dumps(
            {
                "regimes": {
                    "standard": {"per_class": rows},
                    "production": {"per_class": rows},
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def test_fusion_takes_cracks_and_pothole_from_assigned_members(tmp_path: Path) -> None:
    base = cc.load_candidate(
        _metrics(tmp_path / "b.json", dict.fromkeys(cc.CRACKS, 0.6) | {"pothole": 0.0})
    )
    spec = cc.load_candidate(
        _metrics(tmp_path / "s.json", dict.fromkeys(cc.CRACKS, 0.1) | {"pothole": 0.5})
    )
    fused = cc.summarize(
        cc.fuse(
            {"b": base, "s": spec}, dict.fromkeys(cc.CRACKS, "b") | {"pothole": "s"}
        )
    )
    assert fused["standard"]["per_class"]["pothole"]["ap50"] == 0.5
    assert fused["standard"]["map50"] == round((0.6 * 3 + 0.5) / 4, 4)
    assert cc.crack_drop(fused, cc.summarize(base)) == 0.0
    assert cc.crack_drop(cc.summarize(spec), cc.summarize(base)) == 0.5


def test_single_class_specialist_is_only_used_inside_fusion(tmp_path: Path) -> None:
    base = cc.load_candidate(
        _metrics(tmp_path / "b.json", dict.fromkeys(cc.CLASSES, 0.5))
    )
    spec = cc.load_candidate(_metrics(tmp_path / "p.json", {"pothole": 0.7}))
    fused = cc.summarize(
        cc.fuse(
            {"b": base, "p": spec}, dict.fromkeys(cc.CRACKS, "b") | {"pothole": "p"}
        )
    )
    assert fused["standard"]["per_class"]["pothole"]["ap50"] == 0.7
