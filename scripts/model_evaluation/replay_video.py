"""Replay a recorded drive through VisionPipeline with a fusion config and report the events.

Runs the same detector stack as the live worker (FusionDetector + ByteTrack + EventDeduplicator)
on a video file and writes a JSON report:

- events: class, first/last seen second, confirmation second, hits, max confidence, best box
- per-class event counts, optional per-window frame/event counts (`--window 9.5:12.7`)
- measured speed: pipeline FPS / ms per frame (inference + tracking + dedup, CUDA-synced) and
  wall-clock FPS of the whole replay (decode + annotation included)

Live-like options: `--frame-step` / `--target-fps` drop frames like the live stream reader does
(the frame index is renumbered per processed frame, as in StreamSource).

Post-tracking variants are evaluated offline and exactly: class thresholds above the member
threshold (`class_min_confidence`) and `min_track_frames` act after ByteTrack, so re-running the
deduplicator on the recorded tracked detections gives the same events as a live run would
(`--sweep-min-track-frames 3 5 --sweep-class-threshold alligator_crack=0.2,0.3,0.4`). The variant
equal to the primary settings is checked against the pipeline's own events.

Example (repo root):
  .venv/Scripts/python.exe -m scripts.model_evaluation.replay_video \
      --video storage/recordings/session_55_part001.mp4 --fusion vision/configs/fusion_v1.yaml \
      --device cuda --window 9.5:12.7 --output replay.json --annotated-out replay.mp4
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------------------
# Frame source with live-like frame dropping
# --------------------------------------------------------------------------------------


def keep_frame_indices(
    total: int, src_fps: float, *, step: int = 1, target_fps: float | None = None
):
    """Source frame indices kept for processing (every `step`-th, or resampled to target_fps)."""
    if target_fps is None or target_fps >= src_fps:
        return list(range(0, total, max(1, step)))
    kept: list[int] = []
    next_t = 0.0
    for idx in range(total):
        t = idx / src_fps
        if t + 1e-9 >= next_t:
            kept.append(idx)
            next_t += 1.0 / target_fps
    return kept


def _make_source(
    video: Path, *, step: int, target_fps: float | None, max_frames: int | None
):
    import cv2
    from roadguard_vision.errors import SourceOpenError
    from roadguard_vision.sources.base import FrameSource
    from roadguard_vision.types import FramePacket, SourceType

    class ReplaySource(FrameSource):
        """Sequential video reader that drops frames like the live stream reader."""

        def __init__(self) -> None:
            self._capture: Any = None
            self._kept: set[int] = set()
            self._src_idx = 0
            self._out_idx = 0
            self.fps = 0.0
            self.total = 0
            self.size: tuple[int, int] = (0, 0)

        @property
        def is_open(self) -> bool:
            return self._capture is not None

        @property
        def source_type(self) -> SourceType:
            return SourceType.VIDEO

        @property
        def source_name(self) -> str:
            return video.name

        def open(self) -> None:
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise SourceOpenError(f"Video açılamadı: {video}")
            self._capture = capture
            self.fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 15.0
            self.total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.size = (
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            kept = keep_frame_indices(
                self.total, self.fps, step=step, target_fps=target_fps
            )
            if max_frames is not None:
                kept = kept[:max_frames]
            self._kept = set(kept)
            self._last = max(kept) if kept else -1
            self._src_idx = 0
            self._out_idx = 0

        def read(self) -> FramePacket | None:
            if self._capture is None:
                raise SourceOpenError("Kaynak açılmadan kare okunamaz.")
            while self._src_idx <= self._last:
                idx = self._src_idx
                self._src_idx += 1
                if idx not in self._kept:
                    if not self._capture.grab():
                        return None
                    continue
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    return None
                packet = FramePacket(
                    frame_index=self._out_idx,
                    image=frame,
                    source_type=SourceType.VIDEO,
                    source_name=video.name,
                    captured_at_utc=datetime.now(UTC),
                    video_position_ms=round(idx * 1000.0 / self.fps),
                )
                self._out_idx += 1
                return packet
            return None

        def close(self) -> None:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    return ReplaySource()


# --------------------------------------------------------------------------------------
# Track log -> events (offline, mirrors EventDeduplicator exactly)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoggedDetection:
    track_id: int
    raw_class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h (full frame)


@dataclass(slots=True)
class LoggedFrame:
    frame_index: int
    t_s: float
    detections: list[LoggedDetection]


@dataclass(slots=True)
class _Segment:
    raw_class_name: str
    first_s: float
    last_s: float
    last_frame: int
    hits: int = 0
    max_conf: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    confirmed_s: float | None = None
    event_key: str | None = None
    windows: dict[str, int] = field(default_factory=dict)


def evaluate_log(
    frames: Sequence[LoggedFrame],
    *,
    min_track_frames: int,
    class_thresholds: dict[str, float] | None = None,
    max_missing_frames: int = 30,
    session_id: str = "replay",
    frame_size: tuple[int, int] = (1280, 720),
) -> dict:
    """Re-run EventDeduplicator over logged tracked detections with stricter class bars."""
    from roadguard_vision.tracking.deduplicator import (
        DeduplicatorConfig,
        EventDeduplicator,
    )
    from roadguard_vision.types import (
        BoundingBox,
        DamageType,
        Detection,
        FramePacket,
        SourceType,
        TrackedDetection,
    )

    bars = class_thresholds or {}
    dedup = EventDeduplicator(
        session_id,
        DeduplicatorConfig(
            min_track_frames=min_track_frames, max_missing_frames=max_missing_frames
        ),
    )
    blank = _Blank(frame_size)
    open_segments: dict[int, _Segment] = {}
    events: list[_Segment] = []
    for frame in frames:
        # Same expiry rule as EventDeduplicator._prune_expired (before processing the frame).
        for tid in [
            t
            for t, s in open_segments.items()
            if frame.frame_index - s.last_frame > max_missing_frames
        ]:
            del open_segments[tid]
        kept = [
            d
            for d in frame.detections
            if d.confidence >= bars.get(d.raw_class_name, 0.0)
        ]
        packet = FramePacket(
            frame_index=frame.frame_index,
            image=blank,
            source_type=SourceType.VIDEO,
            source_name="replay",
            captured_at_utc=datetime.now(UTC),
            video_position_ms=round(frame.t_s * 1000),
        )
        tracked = [
            TrackedDetection(
                track_id=d.track_id,
                detection=Detection(
                    class_id=0,
                    raw_class_name=d.raw_class_name,
                    damage_type=DamageType.POTHOLE
                    if d.raw_class_name == "pothole"
                    else DamageType.CRACK,
                    confidence=d.confidence,
                    bbox=BoundingBox(*d.bbox),
                ),
            )
            for d in kept
        ]
        for d in kept:
            seg = open_segments.get(d.track_id)
            if seg is None:
                seg = _Segment(
                    d.raw_class_name, frame.t_s, frame.t_s, frame.frame_index
                )
                open_segments[d.track_id] = seg
            seg.last_s, seg.last_frame = frame.t_s, frame.frame_index
            seg.hits += 1
            if d.confidence > seg.max_conf:
                seg.max_conf, seg.bbox = d.confidence, d.bbox
        for event in dedup.process(packet, tracked):
            seg = open_segments[event.track_id]  # type: ignore[index]
            seg.confirmed_s = frame.t_s
            seg.event_key = event.event_key
            events.append(seg)
    dedup.finalize()

    rows = [
        {
            "event_key": s.event_key,
            "class": s.raw_class_name,
            "first_seen_s": round(s.first_s, 2),
            "confirmed_s": round(s.confirmed_s or s.first_s, 2),
            "last_seen_s": round(s.last_s, 2),
            "hits": s.hits,
            "max_confidence": round(s.max_conf, 3),
            "bbox_xywh": list(s.bbox),
        }
        for s in sorted(events, key=lambda s: (s.first_s, s.event_key or ""))
    ]
    return {
        "events": rows,
        "counts": dict(sorted(Counter(r["class"] for r in rows).items())),
    }


class _Blank:
    """Stand-in image: the deduplicator only reads `.shape[:2]`."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.shape = (size[1], size[0], 3)


def window_stats(
    frames: Sequence[LoggedFrame],
    events: Iterable[dict],
    window: tuple[float, float],
    *,
    class_thresholds: dict[str, float] | None = None,
) -> dict:
    """Per class: processed frames in the window with a kept detection, max conf, events."""
    bars = class_thresholds or {}
    lo, hi = window
    frames_in = [f for f in frames if lo <= f.t_s <= hi]
    per_class: dict[str, dict] = {}
    for f in frames_in:
        seen: dict[str, float] = {}
        for d in f.detections:
            if d.confidence < bars.get(d.raw_class_name, 0.0):
                continue
            seen[d.raw_class_name] = max(seen.get(d.raw_class_name, 0.0), d.confidence)
        for name, conf in seen.items():
            stats = per_class.setdefault(
                name, {"frames": 0, "max_confidence": 0.0, "events": 0}
            )
            stats["frames"] += 1
            stats["max_confidence"] = round(max(stats["max_confidence"], conf), 3)
    for ev in events:
        if ev["first_seen_s"] <= hi and ev["last_seen_s"] >= lo:
            per_class.setdefault(
                ev["class"], {"frames": 0, "max_confidence": 0.0, "events": 0}
            )
            per_class[ev["class"]]["events"] += 1
    return {
        "window_s": [lo, hi],
        "processed_frames": len(frames_in),
        "classes": per_class,
    }


# --------------------------------------------------------------------------------------
# Config overrides
# --------------------------------------------------------------------------------------


def parse_assignments(values: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in values or []:
        key, sep, value = raw.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"Expected NAME=VALUE, got {raw!r}")
        out[key.strip()] = value.strip()
    return out


def apply_overrides(
    config: Any,
    *,
    member_threshold: dict[str, str],
    class_threshold: dict[str, str],
    member_roi: dict[str, str],
    member_tracker: dict[str, str],
) -> Any:
    """Return a FusionConfig with CLI overrides applied (member names / class names)."""
    from roadguard_vision.config import RoiConfig
    from roadguard_vision.detectors.fusion import FusionConfig

    raw = config.model_dump()
    by_name = {m["name"]: m for m in raw["members"]}
    for mapping in (member_threshold, member_roi, member_tracker):
        unknown = set(mapping) - set(by_name)
        if unknown:
            raise ValueError(f"Unknown fusion member(s): {sorted(unknown)}")
    for name, value in member_threshold.items():
        by_name[name]["min_confidence"] = float(value)
    for name, value in member_roi.items():
        if value.lower() in {"none", "off"}:
            by_name[name]["roi"] = None
            continue
        parts = value.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"ROI must be top:bottom[:imgsz], got {value!r}")
        by_name[name]["roi"] = RoiConfig(
            top=float(parts[0]),
            bottom=float(parts[1]),
            imgsz=int(parts[2]) if len(parts) == 3 else None,
        ).model_dump()
    for name, value in member_tracker.items():
        by_name[name]["tracker"] = value
    for cls_name, value in class_threshold.items():
        owners = [
            m
            for m in raw["members"]
            if cls_name in m["use_classes"] and not m["single_frame_only"]
        ]
        if not owners:
            raise ValueError(f"No tracking member provides class {cls_name!r}")
        owners[0].setdefault("class_min_confidence", {})[cls_name] = float(value)
    return FusionConfig.model_validate(raw)


# --------------------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------------------


def hardware_info(device: str) -> dict:
    info: dict[str, Any] = {"device": device, "platform": platform.platform()}
    try:
        import torch
        import ultralytics

        info["torch"] = torch.__version__
        info["ultralytics"] = ultralytics.__version__
        if device.startswith("cuda") and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return info


def replay(
    video: Path,
    detector: Any,
    *,
    min_track_frames: int = 3,
    session_threshold: float = 0.35,
    frame_step: int = 1,
    target_fps: float | None = None,
    max_frames: int | None = None,
    warmup_frames: int = 10,
    windows: Sequence[tuple[float, float]] = (),
    annotated_out: Path | None = None,
    roi_lines: Sequence[tuple[float, float]] = (),
) -> dict:
    from roadguard_vision.config import PipelineConfig
    from roadguard_vision.pipeline.pipeline import VisionPipeline

    detector.load()
    detector.set_confidence_threshold(session_threshold)
    pipeline_cfg = PipelineConfig(min_track_frames=min_track_frames)
    if warmup_frames > 0:  # CUDA init / cuDNN autotune outside the measured run
        VisionPipeline(detector, session_id="warmup", pipeline_config=pipeline_cfg).run(
            _make_source(video, step=1, target_fps=None, max_frames=warmup_frames)
        )

    source = _make_source(
        video, step=frame_step, target_fps=target_fps, max_frames=max_frames
    )
    log: list[LoggedFrame] = []
    writer: Any = None

    def on_frame(result: Any) -> None:
        nonlocal writer
        t_s = (result.packet.video_position_ms or 0) / 1000.0
        log.append(
            LoggedFrame(
                frame_index=result.packet.frame_index,
                t_s=t_s,
                detections=[
                    LoggedDetection(
                        track_id=int(item.track_id),
                        raw_class_name=item.detection.raw_class_name,
                        confidence=float(item.detection.confidence),
                        bbox=(
                            item.detection.bbox.x,
                            item.detection.bbox.y,
                            item.detection.bbox.width,
                            item.detection.bbox.height,
                        ),
                    )
                    for item in result.detections
                ],
            )
        )
        if annotated_out is not None:
            import cv2

            canvas = result.annotated_image
            h, w = canvas.shape[:2]
            for top, bottom in roi_lines:
                for frac in (top, bottom):
                    y = round(frac * h)
                    cv2.line(canvas, (0, y), (w, y), (0, 200, 0), 1)
            cv2.putText(
                canvas,
                f"t={t_s:6.2f}s",
                (w - 170, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            if writer is None:
                out_fps = (
                    source.fps / max(1, frame_step)
                    if target_fps is None
                    else target_fps
                )
                annotated_out.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(annotated_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h)
                )
            writer.write(canvas)

    pipeline = VisionPipeline(
        detector, session_id="replay", pipeline_config=pipeline_cfg
    )
    wall_start = time.perf_counter()
    try:
        summary = pipeline.run(source, on_frame=on_frame)
    finally:
        if writer is not None:
            writer.release()
    wall_s = time.perf_counter() - wall_start

    evaluated = evaluate_log(
        log,
        min_track_frames=min_track_frames,
        session_id="replay",
        frame_size=source.size,
    )
    pipeline_keys = sorted(r.event.event_key for r in summary.emitted_events)
    offline_keys = sorted(e["event_key"] for e in evaluated["events"])
    m = summary.metrics
    return {
        "log": log,
        "frame_size": list(source.size),
        "source_fps": source.fps,
        "source_frames": source.total,
        "processed_frames": summary.total_frames,
        "events": evaluated["events"],
        "counts": evaluated["counts"],
        "offline_matches_pipeline": pipeline_keys == offline_keys,
        "windows": [window_stats(log, evaluated["events"], w) for w in windows],
        "speed": {
            "pipeline_avg_fps": round(m.avg_fps, 2),
            "pipeline_avg_total_ms": round(m.avg_total_ms, 2),
            "inference_avg_ms": round(m.avg_inference_ms, 2),
            "inference_p50_ms": round(m.p50_inference_ms, 2),
            "inference_p95_ms": round(m.p95_inference_ms, 2),
            "wall_fps": round(summary.total_frames / wall_s, 2) if wall_s > 0 else 0.0,
            "note": "pipeline = inference+tracking+dedup (CUDA-synced); wall adds decode+annotate",
        },
    }


def sweep(
    log: Sequence[LoggedFrame],
    *,
    min_track_frames: Sequence[int],
    class_grid: dict[str, Sequence[float]],
    windows: Sequence[tuple[float, float]],
    frame_size: tuple[int, int],
) -> list[dict]:
    names = sorted(class_grid)
    rows = []
    for mtf in min_track_frames:
        for combo in (
            itertools.product(*(class_grid[n] for n in names)) if names else [()]
        ):
            bars = dict(zip(names, combo, strict=True))
            ev = evaluate_log(
                log, min_track_frames=mtf, class_thresholds=bars, frame_size=frame_size
            )
            rows.append(
                {
                    "min_track_frames": mtf,
                    "class_thresholds": bars,
                    "counts": ev["counts"],
                    "pothole_events_s": [
                        [e["first_seen_s"], e["last_seen_s"], e["max_confidence"]]
                        for e in ev["events"]
                        if e["class"] == "pothole"
                    ],
                    "windows": [
                        window_stats(log, ev["events"], w, class_thresholds=bars)
                        for w in windows
                    ],
                }
            )
    return rows


def _parse_window(raw: str) -> tuple[float, float]:
    lo, sep, hi = raw.partition(":")
    if not sep:
        raise argparse.ArgumentTypeError("window must be START:END seconds")
    return float(lo), float(hi)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--label", default=None, help="Free-form run label stored in the JSON"
    )
    parser.add_argument("--min-track-frames", type=int, default=3)
    parser.add_argument("--session-threshold", type=float, default=0.35)
    parser.add_argument(
        "--member-threshold",
        action="append",
        help="MEMBER=VALUE (sets member min_confidence)",
    )
    parser.add_argument(
        "--class-threshold",
        action="append",
        help="CLASS=VALUE: stricter post-tracking bar (class_min_confidence of the owning member)",
    )
    parser.add_argument(
        "--member-roi", action="append", help="MEMBER=top:bottom[:imgsz] or off"
    )
    parser.add_argument(
        "--member-tracker", action="append", help="MEMBER=tracker yaml path"
    )
    skip = parser.add_mutually_exclusive_group()
    skip.add_argument("--frame-step", type=int, default=1)
    skip.add_argument("--target-fps", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--window", action="append", type=_parse_window, default=[])
    parser.add_argument("--sweep-min-track-frames", type=int, nargs="+")
    parser.add_argument(
        "--sweep-class-threshold",
        action="append",
        help="CLASS=v1,v2,... (offline, post-tracking)",
    )
    parser.add_argument("--annotated-out", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--log-out", type=Path, help="Optional per-frame tracked detection log"
    )
    args = parser.parse_args(argv)

    try:
        from roadguard_vision.config import PipelineConfig
        from roadguard_vision.detectors.fusion import FusionDetector, load_fusion_config

        config = apply_overrides(
            load_fusion_config(args.fusion),
            member_threshold=parse_assignments(args.member_threshold),
            class_threshold=parse_assignments(args.class_threshold),
            member_roi=parse_assignments(args.member_roi),
            member_tracker=parse_assignments(args.member_tracker),
        )
        detector = FusionDetector.from_config(
            config, base_dir=REPO, pipeline_config=PipelineConfig(device=args.device)
        )
        roi_lines = [
            (m.roi.top, m.roi.bottom) for m in config.members if m.roi is not None
        ]
        result = replay(
            args.video,
            detector,
            min_track_frames=args.min_track_frames,
            session_threshold=args.session_threshold,
            frame_step=args.frame_step,
            target_fps=args.target_fps,
            max_frames=args.max_frames,
            warmup_frames=args.warmup_frames,
            windows=args.window,
            annotated_out=args.annotated_out,
            roi_lines=roi_lines,
        )
        log = result.pop("log")
        report: dict[str, Any] = {
            "label": args.label,
            "video": str(args.video),
            "fusion_config": str(args.fusion),
            "effective_members": [
                m.model_dump(exclude={"weights", "classes_config"})
                | {"weights": Path(m.weights).name}
                for m in config.members
            ],
            "min_track_frames": args.min_track_frames,
            "frame_step": args.frame_step,
            "target_fps": args.target_fps,
            "hardware": hardware_info(detector.device),
            **result,
        }
        if args.sweep_min_track_frames or args.sweep_class_threshold:
            grid = {
                k: [float(x) for x in v.split(",")]
                for k, v in parse_assignments(args.sweep_class_threshold).items()
            }
            report["sweep"] = sweep(
                log,
                min_track_frames=args.sweep_min_track_frames or [args.min_track_frames],
                class_grid=grid,
                windows=args.window,
                frame_size=tuple(result["frame_size"]),  # type: ignore[arg-type]
            )
        detector.close()
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    brief = {
        k: report[k]
        for k in ("label", "counts", "offline_matches_pipeline", "speed", "windows")
    }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if args.log_out:
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(
            json.dumps(
                [
                    {
                        "frame": f.frame_index,
                        "t_s": round(f.t_s, 3),
                        "dets": [
                            [
                                d.track_id,
                                d.raw_class_name,
                                round(d.confidence, 3),
                                list(d.bbox),
                            ]
                            for d in f.detections
                        ],
                    }
                    for f in log
                ]
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
