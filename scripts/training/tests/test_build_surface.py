from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.training import build_surface_v1 as b


def test_ssv_items_maps_classes_and_splits() -> None:
    rows = [
        {"mapillary_image_id": "11", "surface_type": "concrete", "train": "True"},
        {"mapillary_image_id": "12", "surface_type": "sett", "train": "False"},
        {"mapillary_image_id": "13", "surface_type": "gravel", "train": "True"},
    ]
    assert b.ssv_items(rows) == [("train", "asphalt", "11"), ("val", "paving", "12")]


def test_ssv_items_rejects_non_numeric_ids() -> None:
    rows = [{"mapillary_image_id": "../x", "surface_type": "asphalt", "train": "True"}]
    with pytest.raises(ValueError, match="Non-numeric"):
        b.ssv_items(rows)


def test_field_items_skips_mixed_and_invalid_and_rejects_paths(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "frame_file,surface\na.jpg,asfalt\nb.jpg,parke\nc.jpg,karisik\nd.jpg,gecersiz\n",
        encoding="utf-8",
    )
    assert b.field_items(csv_path) == [("asphalt", "a.jpg"), ("paving", "b.jpg")]
    csv_path.write_text("frame_file,surface\n../../x.jpg,parke\n", encoding="utf-8")
    with pytest.raises(ValueError):
        b.field_items(csv_path)


def test_synthetic_hood_darkens_the_bottom_and_keeps_the_top() -> None:
    crop = np.full((100, 100, 3), 220, dtype=np.uint8)
    out = b.add_synthetic_hood(crop, np.random.default_rng(0))
    assert out.shape == crop.shape and out.dtype == np.uint8
    assert out[-5:].mean() < 150
    again = b.add_synthetic_hood(crop, np.random.default_rng(0))
    assert np.array_equal(out, again)
    # Bonnet edge is never above 0.14*h (fraction <= 0.6, bulge <= 0.18, tilt <= 0.08).
    for seed in range(200):
        hooded = b.add_synthetic_hood(crop, np.random.default_rng(seed))
        assert np.array_equal(hooded[:10], crop[:10])


def test_build_writes_crops_hood_copies_and_field_test(tmp_path: Path) -> None:
    images = tmp_path / "ssv"
    images.mkdir()
    for mid in ("1", "2"):
        cv2.imwrite(
            str(images / f"{mid}.jpg"), np.full((576, 1024, 3), 128, dtype=np.uint8)
        )
    csv_path = tmp_path / "ssv.csv"
    csv_path.write_text(
        "mapillary_image_id,surface_type,train\n1,asphalt,True\n2,paving_stones,False\n",
        encoding="utf-8",
    )
    field = tmp_path / "field"
    (field / "frames").mkdir(parents=True)
    cv2.imwrite(
        str(field / "frames" / "f1.jpg"), np.zeros((720, 1280, 3), dtype=np.uint8)
    )
    cv2.imwrite(
        str(field / "frames" / "f2.jpg"), np.zeros((720, 1280, 3), dtype=np.uint8)
    )
    (field / "labels.csv").write_text(
        "frame_file,surface,split\nf1.jpg,parke,eval\nf2.jpg,parke,train\n",
        encoding="utf-8",
    )
    extra = tmp_path / "extra"
    extra.mkdir()
    for i in range(3):
        cv2.imwrite(
            str(extra / f"e{i}.jpg"), np.full((720, 1280, 3), 50, dtype=np.uint8)
        )

    out = tmp_path / "out"
    report = b.build(
        ssv_csv=csv_path,
        ssv_images=images,
        output=out,
        field_frames=field,
        size=64,
        extra_train=[b.parse_extra(f"paving={extra}/*.jpg@2*3")],
    )
    assert report["counts"] == {
        "field_test/paving": 1,  # the 'train' field row is never scored
        "train/asphalt": 1,
        "train/asphalt/hood": 1,
        "train/paving/extra0": 6,  # 2 sampled frames x 3 repeats
        "val/paving": 1,
    }
    assert cv2.imread(str(out / "train" / "asphalt" / "ssv_1_hood0.jpg")).shape == (
        64,
        64,
        3,
    )
    assert not list((out / "val").rglob("*hood*"))
    with pytest.raises(FileExistsError):
        b.build(ssv_csv=csv_path, ssv_images=images, output=out)


def test_parse_extra_spec() -> None:
    assert b.parse_extra("paving=C:/a/*.jpg") == b.ExtraSource("paving", "C:/a/*.jpg")
    assert b.parse_extra("asphalt=C:/b/Vid_1_*.jpg@150*2") == b.ExtraSource(
        "asphalt", "C:/b/Vid_1_*.jpg", 150, 2
    )
    for bad in ("gravel=C:/x/*.jpg", "paving", "=C:/x"):
        with pytest.raises(ValueError):
            b.parse_extra(bad)


def test_extra_files_sample_is_seeded_and_limited(tmp_path: Path) -> None:
    for i in range(10):
        (tmp_path / f"f{i}.jpg").write_bytes(b"x")
    source = b.ExtraSource("paving", f"{tmp_path}/*.jpg", limit=4)
    first = b.extra_files(source, seed=1)
    assert len(first) == 4 and first == sorted(first)
    assert b.extra_files(source, seed=1) == first
    assert (
        len(b.extra_files(b.ExtraSource("paving", f"{tmp_path}/*.jpg"), seed=1)) == 10
    )
