"""Demo loader helpers: deterministic clustered coordinates and image selection."""

from pathlib import Path

from app.db.load_demo import DEFAULT_CENTER, demo_points, pick_images
from app.services.geo import haversine_m


def test_demo_points_are_deterministic_clustered_and_near_center() -> None:
    a = demo_points(24, spots=6, seed=3)
    assert a == demo_points(24, spots=6, seed=3)
    assert len(a) == 24 and len(set(a)) == 24
    assert all(haversine_m(*DEFAULT_CENTER, *p) < 4_100 for p in a)
    # Points sharing a spot (i, i+6) are within the jitter box -> recurrence candidates.
    assert all(haversine_m(*a[i], *a[i + 6]) < 80 for i in range(18))


def test_pick_images_prefers_labelled_damage(tmp_path: Path) -> None:
    images = tmp_path / "images" / "val"
    labels = tmp_path / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for name in ("a", "b", "c"):
        (images / f"{name}.jpg").write_bytes(b"x")
    (labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (labels / "b.txt").write_text("")
    (images / "notes.txt").write_text("ignored")
    assert [p.name for p in pick_images(images, 5)] == ["a.jpg"]
