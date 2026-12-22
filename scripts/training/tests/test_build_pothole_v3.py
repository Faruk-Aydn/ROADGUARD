from __future__ import annotations

from pathlib import Path

import pytest

from scripts.training import build_pothole_v3 as b


def test_bucko_video_key_and_split() -> None:
    assert b.bucko_video_key("Clear_weather", "Vid_2_Ca_00000012") == (
        "Clear_weather",
        "Vid_2",
    )
    assert b.bucko_video_key("Sunset", "Vid_7_Su_00000003") == ("Sunset", None)
    assert b.bucko_split(("Clear_weather", "Vid_2")) == "val_bucko"
    assert b.bucko_split(("Sunset", None)) == "test_bucko"
    assert b.bucko_split(("Clear_weather", "Vid_1")) == "train"
    assert b.bucko_split(("Night", None)) == "train"


def test_pothole_only_drops_manholes() -> None:
    text = "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.05 0.05\n\n0 0.7 0.6 0.2 0.1\n"
    assert b.pothole_only(text) == ["0 0.5 0.5 0.1 0.1", "0 0.7 0.6 0.2 0.1"]


def test_select_ssv_negatives_skips_bad_and_other_surfaces() -> None:
    rows = [
        {
            "mapillary_image_id": "1",
            "surface_type": "paving_stones",
            "surface_quality": "good",
        },
        {"mapillary_image_id": "2", "surface_type": "sett", "surface_quality": "bad"},
        {
            "mapillary_image_id": "3",
            "surface_type": "asphalt",
            "surface_quality": "good",
        },
        {
            "mapillary_image_id": "4",
            "surface_type": "sett",
            "surface_quality": "intermediate",
        },
    ]
    assert b.select_ssv_negatives(rows, limit=10, seed=0) == ["1", "4"]
    assert len(b.select_ssv_negatives(rows, limit=1, seed=0)) == 1


def _img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")


def test_build_end_to_end(tmp_path: Path) -> None:
    p1 = tmp_path / "p1"
    for split in ("train", "val"):
        _img(p1 / "images" / split / f"a_{split}.jpg")
        (p1 / "labels" / split).mkdir(parents=True)
        (p1 / "labels" / split / f"a_{split}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )
    bucko = tmp_path / "bucko"
    for folder, stem in (
        ("Clear_weather", "Vid_1_Ca_0001"),
        ("Clear_weather", "Vid_2_Ca_0001"),
        ("Sunset", "Vid_9_Su_0001"),
    ):
        _img(bucko / folder / f"{stem}.jpg")
        (bucko / folder / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n1 0.1 0.1 0.1 0.1\n", encoding="utf-8"
        )
    field = tmp_path / "field"
    _img(field / "f00001.jpg")
    out = tmp_path / "out"

    report = b.build(
        p1_root=p1,
        bucko_root=bucko,
        ssv_csv=None,
        ssv_images=None,
        field_negatives=field,
        output=out,
        ssv_limit=10,
        seed=0,
    )

    assert report["counts"]["train"]["bucko_images"] == 1
    assert report["counts"]["val_bucko"]["bucko_images"] == 1
    assert report["counts"]["test_bucko"]["bucko_images"] == 1
    assert report["counts"]["train"]["field_negatives"] == 1
    lbl = (
        out / "labels" / "val_bucko" / "bucko_Clear_weather_Vid_2_Ca_0001.txt"
    ).read_text(encoding="utf-8")
    assert lbl.strip() == "0 0.5 0.5 0.1 0.1"
    assert (out / "labels" / "train" / "field_f00001.txt").read_text(
        encoding="utf-8"
    ) == ""
    assert (out / "data.yaml").is_file() and (out / "data_bucko.yaml").is_file()

    with pytest.raises(FileExistsError):
        b.build(
            p1_root=p1,
            bucko_root=bucko,
            ssv_csv=None,
            ssv_images=None,
            field_negatives=None,
            output=out,
            ssv_limit=10,
            seed=0,
        )


def test_select_ssv_negatives_rejects_non_numeric_ids() -> None:
    rows = [
        {
            "mapillary_image_id": "../../evil",
            "surface_type": "paving_stones",
            "surface_quality": "good",
        }
    ]
    with pytest.raises(ValueError, match="Non-numeric"):
        b.select_ssv_negatives(rows, limit=10, seed=0)
