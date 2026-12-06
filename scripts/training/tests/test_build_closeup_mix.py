from scripts.training.build_closeup_mix import (
    source_key,
    split_of,
    yolo_lines_from_coco,
    yolo_lines_from_txt,
)


def test_augmented_copies_share_source_and_split() -> None:
    a = source_key("ryukijano", "0004_jpg.rf.f92ab952cd8544f887caf35fcccbcd10.jpg")
    b = source_key("ryukijano", "0004_jpg.rf.0123456789abcdef0123456789abcdef.jpg")
    assert a == b == "ryukijano/0004"
    assert split_of(a) == split_of(b)
    assert source_key("keremberke", "img_0001_jpg.rf.x.jpg") != source_key("ryukijano", "img_0001_jpg.rf.x.jpg")


def test_split_ratios_are_roughly_70_10_20() -> None:
    splits = [split_of(f"d/{i}") for i in range(2000)]
    assert 0.65 < splits.count("train") / 2000 < 0.75
    assert 0.07 < splits.count("val") / 2000 < 0.13
    assert 0.16 < splits.count("test") / 2000 < 0.24


def test_label_conversion_box_polygon_and_coco() -> None:
    assert yolo_lines_from_txt("0 0.5 0.5 0.2 0.4\n") == ["0 0.500000 0.500000 0.200000 0.400000"]
    poly = yolo_lines_from_txt("0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6")
    assert poly == ["0 0.200000 0.400000 0.200000 0.400000"]
    assert yolo_lines_from_txt("0 0.5 0.5 0 0.4") == []
    coco = yolo_lines_from_coco([{"bbox": [10, 20, 30, 40]}], 100, 200)
    assert coco == ["0 0.250000 0.200000 0.300000 0.200000"]


def test_dhash_survives_resize_and_detects_near_duplicates(tmp_path) -> None:
    import cv2
    import numpy as np

    from scripts.training.build_closeup_mix import dhash, near_duplicates

    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (31, 31), 0)
    other = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (31, 31), 0)
    cv2.imwrite(str(tmp_path / "a.jpg"), base)
    cv2.imwrite(str(tmp_path / "a_stretched.jpg"), cv2.resize(base, (640, 640)))  # Roboflow-style
    cv2.imwrite(str(tmp_path / "b.jpg"), other)
    ha, hs, hb = (dhash(tmp_path / n) for n in ("a.jpg", "a_stretched.jpg", "b.jpg"))
    assert near_duplicates([hs, hb], [ha]) == {0}
