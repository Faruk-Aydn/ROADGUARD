"""Fine-tune the P1 pothole specialist on RDD + close-up potholes (P2 -> P3).

Data: scripts/training/build_closeup_mix.py. Starts from P1 weights with a low learning
rate so RDD performance is kept while the close-up view is learned. Validation during
training = RDD val + close-up val; the close-up test split is evaluated separately, once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

DATA = Path("C:/RoadGuardData/prepared/pothole_closeup_v2/data_mix.yaml")
P1 = Path(__file__).resolve().parents[2] / "models/weights/pothole-specialist-p1.pt"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=P1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=2)  # RTX 3050 4 GB
    parser.add_argument("--name", default="P3_pothole_closeup_v2_640")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    YOLO(str(args.weights)).train(
        data=str(args.data),
        imgsz=640,
        epochs=args.epochs,
        patience=6,
        batch=args.batch,
        workers=2,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.1,
        cos_lr=True,
        mosaic=1.0,
        close_mosaic=3,
        scale=0.5,
        seed=42,
        project="C:/RoadGuardData/runs/finetune",
        name=args.name,
        exist_ok=True,
        plots=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
