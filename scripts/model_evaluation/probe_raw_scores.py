"""Raw (untracked, very low threshold) detector scores inside a known damage zone of a video.

Separates "threshold", "resolution" and "model" causes of a miss: for each input mode
(full frame at an imgsz, or a road band crop at an imgsz) it runs plain `predict` at a very
low confidence (default 0.05) on the frames of a time window and reports, per mode, how many
frames have a box of the target class inside the zone and how high those scores get.

- Scores appear only at higher resolution / in the band crop  -> resolution problem.
- Scores exist but stay below the live gates (member 0.15, ByteTrack new track 0.30) -> threshold
  / tracker problem.
- No scores in any mode even at 0.05 -> the model does not see this damage (model problem).

Example:
  python -m scripts.model_evaluation.probe_raw_scores --video storage/recordings/x.mp4 \
      --weights models/weights/pothole-specialist-p1.pt \
      --classes vision/configs/model_classes_p1.yaml --start 9.5 --end 12.7 \
      --zone 450,440,700,600 --mode full:640 --mode band:0.55:0.80:1280 --output out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class InputMode:
    """`full:<imgsz>` or `band:<top>:<bottom>:<imgsz>` (top/bottom as frame-height fractions)."""

    label: str
    imgsz: int
    top: float | None = None
    bottom: float | None = None

    @classmethod
    def parse(cls, raw: str) -> InputMode:
        parts = raw.split(":")
        if parts[0] == "full" and len(parts) == 2:
            return cls(label=raw, imgsz=int(parts[1]))
        if parts[0] == "band" and len(parts) == 4:
            return cls(
                label=raw,
                imgsz=int(parts[3]),
                top=float(parts[1]),
                bottom=float(parts[2]),
            )
        raise ValueError(
            f"Invalid mode {raw!r}; use full:<imgsz> or band:<top>:<bottom>:<imgsz>"
        )

    def crop(self, frame: Any) -> tuple[Any, int]:
        if self.top is None or self.bottom is None:
            return frame, 0
        from roadguard_vision.config import RoiConfig

        y0, y1 = RoiConfig(top=self.top, bottom=self.bottom).rows(int(frame.shape[0]))
        return frame[y0:y1], y0


def center_in_zone(
    box: tuple[float, float, float, float], zone: tuple[int, ...]
) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


def summarize(per_frame: list[dict], gates: tuple[float, ...]) -> dict:
    """Per-mode summary of the per-frame max in-zone score (None = no box in the zone)."""
    in_zone = [f["zone_max"] for f in per_frame if f["zone_max"] is not None]
    return {
        "frames": len(per_frame),
        "frames_with_zone_box": len(in_zone),
        "zone_max_score": round(max(in_zone), 3) if in_zone else None,
        "zone_median_of_frame_max": round(statistics.median(in_zone), 3)
        if in_zone
        else None,
        "frames_at_or_above": {
            f"{g:.2f}": sum(1 for s in in_zone if s >= g) for g in gates
        },
        "outside_zone_max_score": max(
            (f["outside_max"] for f in per_frame if f["outside_max"] is not None),
            default=None,
        ),
    }


def probe(
    video: Path,
    weights: Path,
    classes: Path,
    modes: list[InputMode],
    *,
    start_s: float,
    end_s: float,
    zone: tuple[int, int, int, int],
    target_class: str,
    conf: float,
    device: str,
    gates: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.30),
    model: Any = None,
) -> dict:
    import cv2
    from roadguard_vision.config import (
        compute_file_sha256,
        load_model_classes_config,
        resolve_device,
        validate_model_names,
    )

    classes_cfg = load_model_classes_config(classes)
    if model is None:
        expected = (classes_cfg.weights_sha256 or "").strip().lower()
        if expected and compute_file_sha256(weights) != expected:
            raise ValueError(f"SHA256 mismatch for {weights}")
        from ultralytics import YOLO

        model = YOLO(str(weights))
    names = validate_model_names(classes_cfg, model.names)
    target_ids = {i for i, n in names.items() if n == target_class}
    if not target_ids:
        raise ValueError(f"Model has no class {target_class!r}")
    resolved = resolve_device(device)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 15.0
    first, last = round(start_s * fps), round(end_s * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames: list[tuple[int, Any]] = []
    for idx in range(first, last + 1):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append((idx, frame))
    capture.release()

    results: dict[str, Any] = {}
    for mode in modes:
        per_frame: list[dict] = []
        for idx, frame in frames:
            image, y0 = mode.crop(frame)
            pred = model.predict(
                source=image,
                conf=conf,
                imgsz=mode.imgsz,
                device=resolved,
                verbose=False,
            )
            boxes = []
            if pred and pred[0].boxes is not None and len(pred[0].boxes):
                b = pred[0].boxes
                for xyxy, score, cls in zip(
                    b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist(), strict=True
                ):
                    if int(cls) not in target_ids:
                        continue
                    box = (xyxy[0], xyxy[1] + y0, xyxy[2], xyxy[3] + y0)
                    boxes.append((box, float(score)))
            zone_scores = [s for box, s in boxes if center_in_zone(box, zone)]
            other_scores = [s for box, s in boxes if not center_in_zone(box, zone)]
            per_frame.append(
                {
                    "frame": idx,
                    "t_s": round(idx / fps, 3),
                    "zone_max": round(max(zone_scores), 3) if zone_scores else None,
                    "zone_boxes": [
                        {"xyxy": [round(v) for v in box], "score": round(s, 3)}
                        for box, s in boxes
                        if center_in_zone(box, zone)
                    ],
                    "outside_max": round(max(other_scores), 3)
                    if other_scores
                    else None,
                }
            )
        results[mode.label] = {
            "summary": summarize(per_frame, gates),
            "frames": per_frame,
        }

    return {
        "video": str(video),
        "weights": weights.name,
        "device": resolved,
        "fps": fps,
        "window_s": [start_s, end_s],
        "zone_xyxy": list(zone),
        "target_class": target_class,
        "conf": conf,
        "modes": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument(
        "--zone", required=True, help="x1,y1,x2,y2 in full-frame pixels"
    )
    parser.add_argument("--mode", action="append", required=True, type=InputMode.parse)
    parser.add_argument("--target-class", default="pothole")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    zone = tuple(int(v) for v in args.zone.split(","))
    if len(zone) != 4:
        parser.error("--zone needs four integers")
    try:
        out = probe(
            args.video,
            args.weights,
            args.classes,
            args.mode,
            start_s=args.start,
            end_s=args.end,
            zone=zone,  # type: ignore[arg-type]
            target_class=args.target_class,
            conf=args.conf,
            device=args.device,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v["summary"] for k, v in out["modes"].items()}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
