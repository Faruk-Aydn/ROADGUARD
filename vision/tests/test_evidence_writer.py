"""Tests for atomic, path-safe JPEG EvidenceWriter."""

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.errors import EvidenceWriteError
from roadguard_vision.pipeline import FrameAnnotator
from roadguard_vision.storage import EvidenceWriter
from roadguard_vision.types import BoundingBox, DamageType, Detection

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMAGE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


def _decode_jpeg(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


def test_writes_three_valid_jpegs_and_avoids_collisions(tmp_path: Path) -> None:
    writer = EvidenceWriter(tmp_path / "evidence", thumbnail_max_width=320)
    orig = np.full((720, 1280, 3), 90, dtype=np.uint8)
    ann = FrameAnnotator().annotate(
        orig,
        [
            Detection(
                class_id=3,
                raw_class_name="pothole",
                damage_type=DamageType.POTHOLE,
                confidence=0.84,
                bbox=BoundingBox(x=100, y=100, width=120, height=80),
            )
        ],
    )
    ts = datetime(2026, 11, 30, 18, 15, 0, tzinfo=UTC)

    p1 = writer.write("s1-t4", orig, ann, captured_at_utc=ts)
    p2 = writer.write("s1-t4", orig, ann, captured_at_utc=ts)

    assert p1.original_rel_path.startswith("2026-11-30/s1-t4_")
    assert p1.original_rel_path != p2.original_rel_path
    assert p1.annotated_rel_path != p2.annotated_rel_path
    assert p1.thumbnail_rel_path != p2.thumbnail_rel_path

    for rel in (p1.original_rel_path, p1.annotated_rel_path, p1.thumbnail_rel_path):
        assert (writer.root_dir / rel).is_file()

    thumb_img = _decode_jpeg(writer.root_dir / p1.thumbnail_rel_path)
    assert thumb_img.shape[1] == 320
    assert thumb_img.shape[0] == 180


@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "../escape", "sub/key", "sub\\key", "..", ".hidden"],
)
def test_rejects_path_traversal_and_unsafe_keys(tmp_path: Path, bad_key: str) -> None:
    writer = EvidenceWriter(tmp_path / "evidence")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(EvidenceWriteError):
        writer.write(bad_key, img, img)
    assert not (tmp_path / "evidence").exists()


def test_atomic_rollback_leaves_no_partial_or_temp_files_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = EvidenceWriter(tmp_path / "evidence")
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(EvidenceWriteError):
        writer.write("s1-t1", np.array([], dtype=np.uint8), img)

    call_count = 0
    real_replace = __import__("os").replace

    def _fail_second_replace(src: Path, dst: Path) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("Simulated disk full")
        real_replace(src, dst)

    monkeypatch.setattr("roadguard_vision.storage.evidence_writer.os.replace", _fail_second_replace)
    with pytest.raises(EvidenceWriteError, match="atomik"):
        writer.write("s1-t2", img, img, captured_at_utc=datetime(2026, 11, 30, tzinfo=UTC))

    day_dir = writer.root_dir / "2026-11-30"
    assert list(day_dir.iterdir()) == []


def test_writes_real_road_showcase_evidence(tmp_path: Path) -> None:
    if not SAMPLE_IMAGE_PATH.is_file():
        pytest.skip("Sample showcase image not present.")

    orig = _decode_jpeg(SAMPLE_IMAGE_PATH)
    ann = FrameAnnotator().annotate(orig, [])
    writer = EvidenceWriter(tmp_path / "real_evidence", thumbnail_max_width=320)
    paths = writer.write("s1-real-check", orig, ann)

    decoded_orig = _decode_jpeg(writer.root_dir / paths.original_rel_path)
    decoded_thumb = _decode_jpeg(writer.root_dir / paths.thumbnail_rel_path)
    assert decoded_orig.shape == orig.shape
    assert decoded_thumb.shape[1] == 320
