"""Cloud package must exclude internal_test and ship a valid notebook."""

import json
import zipfile
from pathlib import Path

from scripts.training import package_for_cloud as pkg


def test_package_excludes_internal_test_and_builds_notebook(tmp_path: Path) -> None:
    src = tmp_path / "src"
    for split in ("train", "val", "internal_test"):
        for sub in ("images", "labels"):
            (src / sub / split).mkdir(parents=True)
        (src / "images" / split / f"{split}.jpg").write_bytes(b"jpg")
        (src / "labels" / split / f"{split}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (src / "data.yaml").write_text("names: {0: pothole}\n")

    counts = pkg.package(src, tmp_path / "out")
    assert counts == {"train": 1, "val": 1}
    names = zipfile.ZipFile(tmp_path / "out" / "roadguard_pothole.zip").namelist()
    assert "data.yaml" in names and not any("internal_test" in n for n in names)
    nb = json.loads((tmp_path / "out" / "roadguard_pothole_training.ipynb").read_text())
    assert nb["nbformat"] == 4 and any(c["cell_type"] == "code" for c in nb["cells"])


def test_notebook_code_cells_are_valid_python() -> None:
    import ast

    for kind, text in pkg.NOTEBOOK_CELLS:
        if kind == "code":
            # Strip IPython shell escapes (!pip ...) before parsing.
            source = "\n".join(line for line in text.splitlines() if not line.startswith("!"))
            ast.parse(source)
