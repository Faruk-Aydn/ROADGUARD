"""Measure end-to-end VisionPipeline throughput (tracking + dedup + annotation) on a video.

Uses the same detector construction as the worker: a fusion config when given, otherwise a
single model. Reports the pipeline's own measured FPS/latency (CUDA-synchronized).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def build_detector(
    fusion: Path | None, weights: Path | None, classes: Path | None, device: str
):
    from roadguard_vision.config import PipelineConfig, load_model_classes_config

    cfg = PipelineConfig(device=device)
    if fusion is not None:
        from roadguard_vision.detectors.fusion import FusionDetector, load_fusion_config

        return FusionDetector.from_config(
            load_fusion_config(fusion), base_dir=REPO, pipeline_config=cfg
        )
    from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector

    if weights is None or classes is None:
        raise ValueError(
            "Either --fusion or both --weights and --classes are required."
        )
    return YoloRoadDamageDetector(weights, load_model_classes_config(classes), cfg)


def run(video: Path, detector, device: str, warmup_frames: int = 10) -> dict:
    from roadguard_vision.config import PipelineConfig
    from roadguard_vision.pipeline.pipeline import VisionPipeline
    from roadguard_vision.sources.video import VideoFileSource

    detector.load()
    detector.set_confidence_threshold(0.35)
    pipeline = VisionPipeline(detector, pipeline_config=PipelineConfig(device=device))
    pipeline.run(
        VideoFileSource(video), max_frames=warmup_frames
    )  # warm-up (CUDA init, cudnn)
    detector.reset_tracker()
    summary = VisionPipeline(
        detector, pipeline_config=PipelineConfig(device=device)
    ).run(VideoFileSource(video))
    m = summary.metrics
    return {
        "video": str(video),
        "device": detector.device,
        "frames": summary.total_frames,
        "avg_fps": round(m.avg_fps, 2),
        "avg_inference_ms": round(m.avg_inference_ms, 2),
        "avg_total_ms": round(m.avg_total_ms, 2),
        "events": len(summary.emitted_events),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--fusion", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--classes", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        detector = build_detector(args.fusion, args.weights, args.classes, args.device)
        result = run(args.video, detector, args.device)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
