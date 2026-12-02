"""Pothole specialist dataset derivation."""

from pathlib import Path

import pytest
import yaml

from scripts.training import build_pothole_specialist as bps


def _make_source(root: Path) -> None:
    rows = {
        "train": {
            "p1": "3 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n",
            "c1": "0 0.1 0.1 0.1 0.1\n",
            "c2": "1 0.3 0.3 0.1 0.1\n",
            "e1": "",
            "e2": "",
        },
        "val": {"vp": "3 0.4 0.4 0.2 0.2\n", "vc": "2 0.5 0.5 0.3 0.3\n"},
        "internal_test": {"tp": "3 0.4 0.4 0.2 0.2\n"},
    }
    for split, items in rows.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for stem, text in items.items():
            (root / "images" / split / f"{stem}.jpg").write_bytes(b"jpg")
            (root / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")


def test_build_keeps_only_potholes_reindexed_and_samples_negatives(
    tmp_path: Path,
) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    _make_source(src)
    report = bps.build(src, out, negative_ratio=2.0, seed=1)

    train = report["splits"]["train"]
    assert (
        train["pothole_images"],
        train["pothole_boxes"],
        train["negative_images"],
    ) == (1, 1, 2)
    assert (
        out / "labels" / "train" / "p1.txt"
    ).read_text().strip() == "0 0.5 0.5 0.1 0.1"

    val = report["splits"]["val"]
    assert val["total_images"] == 2 and val["negative_images"] == 1  # full val kept
    assert (out / "labels" / "val" / "vc.txt").read_text() == ""

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "pothole"} and data["test"] == "images/internal_test"
    # Source untouched.
    assert (src / "labels" / "train" / "p1.txt").read_text().startswith("3 ")


def test_build_refuses_output_inside_source(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _make_source(src)
    with pytest.raises(ValueError):
        bps.build(src, src / "nested")
