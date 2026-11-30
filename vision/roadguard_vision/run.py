"""Standalone CLI entrypoint for RoadGuard computer vision pipeline."""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

import cv2
from pydantic import ValidationError

from roadguard_vision.config import PipelineConfig, load_model_classes_config
from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector
from roadguard_vision.errors import VisionError
from roadguard_vision.pipeline.pipeline import PipelineSummary, VisionPipeline
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.sources.camera import CameraSource
from roadguard_vision.sources.image import ImageSource
from roadguard_vision.sources.video import VideoFileSource
from roadguard_vision.storage.evidence_writer import EvidenceWriter
from roadguard_vision.types import FrameResult

VISION_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
DEFAULT_CLASSES_CONFIG = VISION_ROOT / "configs" / "model_classes.yaml"
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm", ".m4v"}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for `roadguard_vision.run`."""
    parser = argparse.ArgumentParser(
        prog="python -m roadguard_vision.run",
        description="RoadGuard bağımsız yol hasarı tespit ve takip CLI aracı.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Girdi yolu (görsel/video dosyası) veya kamera indeksi (ör. 0).",
    )
    parser.add_argument(
        "--source-type",
        choices=["image", "video", "demo", "camera"],
        default=None,
        help="Kaynak türü. Belirtilmezse --source değerinden otomatik çıkarılır.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"YOLO model ağırlık dosyası (.pt). Varsayılan: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--classes-config",
        type=Path,
        default=DEFAULT_CLASSES_CONFIG,
        help=f"Sınıf eşleştirme YAML dosyası. Varsayılan: {DEFAULT_CLASSES_CONFIG}",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Çalışma cihazı ('auto', 'cpu', 'cuda', 'cuda:0'). Varsayılan: auto",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Kanıt görsellerinin kaydedileceği kök dizin (opsiyonel).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Minimum güven eşiği (0.01 - 0.99). Varsayılan: 0.35",
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=3,
        help="Olay üretimi için gereken minimum ardışık takip karesi. Varsayılan: 3",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="İşlenecek maksimum kare sayısı (video/kamera için opsiyonel sınır).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="İşlenen kareleri OpenCV penceresinde canlı göster (q veya ESC ile çıkılır).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Hata durumunda ayrıntılı Python traceback çıktısı göster.",
    )
    return parser


def _resolve_source_type(source: str | None, explicit_type: str | None) -> str:
    if explicit_type is not None:
        return explicit_type
    if source is None:
        return "camera"
    if source.strip().isdigit():
        return "camera"
    if Path(source).suffix.lower() in _VIDEO_EXTENSIONS:
        return "video"
    return "image"


def _build_source(
    source: str | None,
    source_type: str,
    pipeline_config: PipelineConfig,
) -> FrameSource:
    if source_type == "camera":
        raw_index = "0" if source is None else source.strip()
        try:
            device_index = int(raw_index)
        except ValueError as exc:
            raise ValueError(
                f"Kamera kaynak indeksi geçerli bir tam sayı olmalıdır: {source!r}"
            ) from exc
        return CameraSource(
            device_index=device_index,
            target_width=pipeline_config.target_width,
            target_height=pipeline_config.target_height,
        )

    if source is None or not source.strip():
        raise ValueError(f"'{source_type}' kaynak türü için --source parametresi zorunludur.")

    if source_type == "image":
        return ImageSource(source)

    return VideoFileSource(source, is_demo=(source_type == "demo"))


def format_summary(summary: PipelineSummary, *, device: str) -> str:
    """Render a concise human-readable Turkish execution summary."""
    lines = [
        "=== RoadGuard Vision — Analiz Özeti ===",
        f"Oturum ID           : {summary.session_id}",
        f"Kaynak              : {summary.source_type.value} ({summary.source_name})",
        f"Cihaz               : {device}",
        f"İşlenen Kare        : {summary.total_frames}",
        f"Hasarlı Kare        : {summary.frames_with_detections}",
        f"Toplam Tespit       : {summary.total_detections}",
        f"Çıkarılan Benzersiz Olay: {len(summary.emitted_events)}",
        f"Ölçülen FPS         : {summary.metrics.avg_fps:.2f}",
        (
            "Inference Gecikmesi : "
            f"ort={summary.metrics.avg_inference_ms:.2f} ms, "
            f"p95={summary.metrics.p95_inference_ms:.2f} ms"
        ),
        f"Toplam Kare Süresi  : ort={summary.metrics.avg_total_ms:.2f} ms",
    ]

    if summary.deduplication is not None:
        lines.append(
            "Elenen Doğrulanmamış Takip: "
            f"{summary.deduplication.discarded_unconfirmed_count} "
            f"(takipsiz atlanan: {summary.deduplication.skipped_untracked_count})"
        )

    if summary.interrupted:
        lines.append("Durum               : Kullanıcı tarafından kesildi (kısmi özet)")

    if summary.evidence_root is not None:
        lines.append(f"Kanıt Dizini        : {summary.evidence_root}")
    else:
        lines.append("Kanıt Dizini        : kaydedilmedi (--output belirtilmedi)")

    if summary.emitted_events:
        lines.append("--- Tespit Edilen Olaylar ---")
        for item in summary.emitted_events:
            ev = item.event
            track_info = f"track=#{ev.track_id}" if ev.track_id is not None else "tekil-kare"
            evidence_info = (
                f" -> {item.evidence.annotated_rel_path}" if item.evidence is not None else ""
            )
            lines.append(
                f"  [{ev.event_key}] {ev.damage_type.value} ({ev.raw_class_name}) "
                f"güven={ev.confidence:.2f} {track_info} "
                f"bbox=({ev.bbox.x},{ev.bbox.y},{ev.bbox.width}x{ev.bbox.height})"
                f"{evidence_info}"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX-style exit status codes."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    detector: YoloRoadDamageDetector | None = None

    try:
        try:
            pipeline_config = PipelineConfig(
                device=args.device,
                confidence_threshold=args.conf,
                min_track_frames=args.min_track_frames,
            )
        except ValidationError as exc:
            raise ValueError(f"Geçersiz yapılandırma parametresi: {exc}") from exc

        if not args.classes_config.is_file():
            raise VisionError(f"Sınıf yapılandırma dosyası bulunamadı: {args.classes_config}")

        classes_config = load_model_classes_config(args.classes_config)
        source_type = _resolve_source_type(args.source, args.source_type)
        source = _build_source(args.source, source_type, pipeline_config)
        detector = YoloRoadDamageDetector(args.model, classes_config, pipeline_config)
        evidence_writer = EvidenceWriter(args.output) if args.output is not None else None

        pipeline = VisionPipeline(
            detector,
            pipeline_config=pipeline_config,
            evidence_writer=evidence_writer,
        )

        stop_requested = False

        def _should_stop() -> bool:
            return stop_requested

        def _show_frame(result: FrameResult) -> None:
            nonlocal stop_requested
            if result.annotated_image is None:
                return
            cv2.imshow("RoadGuard Vision", result.annotated_image)
            key = cv2.waitKey(1 if result.packet.source_type.value != "IMAGE" else 0) & 0xFF
            if key in (ord("q"), 27):
                stop_requested = True

        summary = pipeline.run(
            source,
            max_frames=args.max_frames,
            on_frame=_show_frame if args.show else None,
            should_stop=_should_stop if args.show else None,
        )
        resolved_device = detector.device or pipeline_config.device
        print(format_summary(summary, device=resolved_device))
        return 130 if summary.interrupted else 0

    except (VisionError, ValueError) as exc:
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        print(f"Hata: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        print(f"Beklenmeyen hata: {exc}", file=sys.stderr)
        return 1
    finally:
        if detector is not None:
            detector.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
