"""Package the pothole specialist dataset + a ready-to-run notebook for Kaggle/Colab GPUs.

Only train and val are packaged; internal_test never leaves the machine, so it stays a
clean final check. The notebook trains larger/higher-resolution pothole models and
reports val metrics with the same thresholds-free protocol (conf=0.001, iou=0.45).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import yaml

DEFAULT_SOURCE = Path("C:/RoadGuardData/RDD2022/prepared/pothole_specialist")
DEFAULT_OUTPUT = Path("C:/RoadGuardData/cloud_package")
SPLITS = ("train", "val")

NOTEBOOK_CELLS = [
    (
        "markdown",
        (
            "# RoadGuard — Pothole specialist training (cloud GPU)\n"
            "1. Add the uploaded dataset `roadguard-pothole` to this notebook (Kaggle: *Add Data*).\n"
            "2. Turn on a GPU accelerator (T4 / P100).\n3. *Run all*. Download the `outputs/` folder "
            "(Output tab) when it finishes."
        ),
    ),
    (
        "code",
        "!pip -q install ultralytics==8.3.* \nimport ultralytics; ultralytics.checks()",
    ),
    (
        "code",
        (
            "import glob, os, yaml, zipfile, pathlib\n"
            "zips = glob.glob('/kaggle/input/**/roadguard_pothole.zip', recursive=True) or "
            "glob.glob('/content/**/roadguard_pothole.zip', recursive=True)\n"
            "root = pathlib.Path('/kaggle/working' if os.path.isdir('/kaggle') else '/content') / 'data'\n"
            "if zips:\n    zipfile.ZipFile(zips[0]).extractall(root)\n"
            "else:\n    # Kaggle auto-extracts uploaded zips into a folder\n"
            "    root = pathlib.Path(glob.glob('/kaggle/input/**/data.yaml', recursive=True)[0]).parent\n"
            "cfg = yaml.safe_load(open(root / 'data.yaml'))\ncfg['path'] = str(root)\n"
            "yaml.safe_dump(cfg, open('/tmp/data.yaml', 'w'))\nprint(cfg)"
        ),
    ),
    (
        "code",
        (
            "# Kaggle stops a session after 12 h: run ONE experiment per session.\n"
            "# First session: EXPERIMENT = 'C1'. Next session (optional): 'C2'.\n"
            "EXPERIMENT = 'C1'\n"
            "EXPERIMENTS = {\n"
            "    # name, starting weights, imgsz, batch\n"
            "    'C1': ('C1_yolo11m_1024', 'yolo11m.pt', 1024, 8),\n"
            "    'C2': ('C2_yolo11s_1024', 'yolo11s.pt', 1024, 16),\n"
            "}\n"
            "TIME_BUDGET_HOURS = 10.5  # training stops itself before the 12 h limit"
        ),
    ),
    (
        "code",
        (
            "from ultralytics import YOLO\nimport json, shutil, torch\n"
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - turn on GPU!')\n"
            "out = pathlib.Path('outputs'); out.mkdir(exist_ok=True)\n"
            "name, weights, imgsz, batch = EXPERIMENTS[EXPERIMENT]\n"
            "model = YOLO(weights)\n"
            "model.train(data='/tmp/data.yaml', imgsz=imgsz, batch=batch, epochs=80, patience=15,\n"
            "            time=TIME_BUDGET_HOURS, optimizer='AdamW', lr0=0.001, cos_lr=True,\n"
            "            mosaic=1.0, close_mosaic=10, copy_paste=0.3, scale=0.6, seed=42,\n"
            "            workers=4, project='runs', name=name, exist_ok=True)\n"
            "shutil.copy(f'runs/{name}/weights/best.pt', out / f'{name}.pt')\n"
            "shutil.copy(f'runs/{name}/results.csv', out / f'{name}_results.csv')"
        ),
    ),
    (
        "code",
        (
            "best = YOLO(str(out / f'{name}.pt'))\n"
            "m = best.val(data='/tmp/data.yaml', split='val', imgsz=imgsz, conf=0.001, iou=0.45)\n"
            "summary = {name: {'imgsz': imgsz, 'ap50': float(m.box.map50), 'ap50_95': float(m.box.map)}}\n"
            "json.dump(summary, open(out / f'{name}_summary.json', 'w'), indent=2)\n"
            "print(summary)\nprint('Reference P1 (640 px): ap50 0.3636')"
        ),
    ),
]


def build_notebook(path: Path) -> None:
    cells = []
    for kind, text in NOTEBOOK_CELLS:
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")


def package(source: Path, output: Path) -> dict[str, int]:
    if not (source / "data.yaml").is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    zip_path = output / "roadguard_pothole.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for split in SPLITS:
            n = 0
            for sub in ("images", "labels"):
                folder = source / sub / split
                for f in sorted(folder.iterdir()):
                    zf.write(f, f"{sub}/{split}/{f.name}")
                    n += sub == "images"
            counts[split] = n
        data = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "names": {0: "pothole"},
        }
        zf.writestr("data.yaml", yaml.safe_dump(data, sort_keys=False))
        zf.writestr(
            "LICENSE_NOTICE.txt",
            "Images: RDD2022 (Arya et al.), CC BY-SA 4.0. Labels derived by RoadGuard "
            "(D40 only). internal_test split intentionally excluded.\n",
        )
    build_notebook(output / "roadguard_pothole_training.ipynb")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        counts = package(args.source, args.output)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
