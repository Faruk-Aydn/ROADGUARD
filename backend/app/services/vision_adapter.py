"""Backend adapter bridging FastAPI/SQLAlchemy sessions with independent roadguard_vision."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from roadguard_vision.config import PipelineConfig, load_model_classes_config
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.fusion import FusionDetector, load_fusion_config
from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector
from roadguard_vision.errors import SourceOpenError
from roadguard_vision.pipeline.pipeline import RecordedEvent, VisionPipeline
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.sources.camera import CameraSource
from roadguard_vision.sources.image import ImageSource
from roadguard_vision.sources.stream import StreamSource
from roadguard_vision.sources.video import VideoFileSource
from roadguard_vision.storage.evidence_writer import EvidenceWriter
from roadguard_vision.types import FrameResult

from app.core.config import REPO_ROOT
from app.models.analysis_session import AnalysisSession
from app.models.enums import SourceType
from app.services.storage_service import IMAGE_EXTENSIONS, StorageService
from app.services.stream_url import stream_url_from_source_name


def parse_camera_index(source_name: str) -> int:
    """Parse `camera:<index>` source names produced by AnalysisService.create_live_session."""
    prefix, _, raw = source_name.partition(":")
    if prefix != "camera" or not raw.isdigit() or int(raw) > 16:
        raise SourceOpenError(f"Geçersiz kamera kaynağı: {source_name!r}")
    return int(raw)


@dataclass(frozen=True, slots=True)
class VisionExecutionResult:
    """Backend-friendly summary returned after executing an AnalysisSession."""

    session_id: int
    source_type: str
    frames_processed: int
    frames_with_detections: int
    total_detections: int
    avg_fps: float
    avg_inference_ms: float
    avg_total_ms: float
    cancelled: bool
    device: str
    events: tuple[RecordedEvent, ...]
    evidence_root: Path | None = None


class VisionAdapter:
    """Translates AnalysisSession jobs into VisionPipeline runs without coupling vision to DB."""

    def __init__(
        self,
        storage_service: StorageService,
        *,
        weights_path: Path | str | None = None,
        classes_config_path: Path | str | None = None,
        device: str = "auto",
        min_track_frames: int = 3,
        detector: BaseDetector | None = None,
        evidence_writer_factory: Callable[[Path], EvidenceWriter] | None = None,
        camera_source_factory: Callable[[int], FrameSource] | None = None,
        stream_source_factory: Callable[[str], FrameSource] | None = None,
        fusion_config_path: Path | str | None = None,
    ) -> None:
        self._storage = storage_service
        self._camera_source_factory = camera_source_factory or (lambda idx: CameraSource(idx))
        self._stream_source_factory = stream_source_factory or (lambda url: StreamSource(url))
        self._device_preference = device
        self._min_track_frames = min_track_frames
        self._evidence_writer_factory = evidence_writer_factory or (
            lambda root: EvidenceWriter(root)
        )

        if detector is not None:
            self._detector: BaseDetector = detector
        elif fusion_config_path is not None:
            fusion_path = Path(fusion_config_path)
            self._detector = FusionDetector.from_config(
                load_fusion_config(fusion_path),
                base_dir=REPO_ROOT,
                pipeline_config=PipelineConfig(device=device, min_track_frames=min_track_frames),
            )
        else:
            if weights_path is None or classes_config_path is None:
                raise ValueError(
                    "weights_path and classes_config_path are required when detector is omitted."
                )
            classes_cfg = load_model_classes_config(classes_config_path)
            pipeline_cfg = PipelineConfig(
                device=device,
                min_track_frames=min_track_frames,
            )
            self._detector = YoloRoadDamageDetector(
                weights_path,
                classes_cfg,
                pipeline_cfg,
            )

    @property
    def is_loaded(self) -> bool:
        return self._detector.is_loaded

    @property
    def device(self) -> str:
        return self._detector.device or self._device_preference

    def load_model(self) -> None:
        """Load the YOLO detector once into memory if not already loaded."""
        if not self._detector.is_loaded:
            self._detector.load()

    def _build_source(self, session: AnalysisSession) -> FrameSource:
        if session.source_type == SourceType.CAMERA.value:
            stream_url = stream_url_from_source_name(session.source_name)
            if stream_url is not None:
                return self._stream_source_factory(stream_url)
            return self._camera_source_factory(parse_camera_index(session.source_name))

        if not session.input_file_path:
            raise SourceOpenError(
                f"Oturum {session.id} için analiz edilecek girdi dosyası yolu tanımlı değil."
            )

        resolved_input = self._storage.resolve_relative_path(session.input_file_path)
        if not resolved_input.is_file():
            raise SourceOpenError(f"Analiz girdi dosyası bulunamadı: {resolved_input}")

        if session.source_type == SourceType.IMAGE.value:
            return ImageSource(resolved_input)
        replay = bool(getattr(session, "realtime_replay", False))
        if session.source_type == SourceType.VIDEO.value:
            return VideoFileSource(resolved_input, is_demo=False, realtime=replay)
        if session.source_type == SourceType.DEMO.value:
            if resolved_input.suffix.lower() in IMAGE_EXTENSIONS:
                return ImageSource(resolved_input, is_demo=True)
            return VideoFileSource(resolved_input, is_demo=True, realtime=replay)

        raise SourceOpenError(f"Worker akışı bu kaynak türünü desteklemiyor: {session.source_type}")

    def _evidence_dir_for_session(self, session_id: int) -> Path:
        root = (self._storage.storage_root / "evidence" / f"s{session_id}").resolve()
        if not root.is_relative_to(self._storage.storage_root):
            raise ValueError("Kanıt dizini depolama kök dizini dışına çıkamaz.")
        return root

    def _release_cuda_cache(self) -> None:
        if not self.device.lower().startswith("cuda"):
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def run_session(
        self,
        session: AnalysisSession,
        *,
        on_frame: Callable[[FrameResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> VisionExecutionResult:
        """Run VisionPipeline for `session`, reusing the loaded detector across jobs."""
        self.load_model()

        set_conf = getattr(self._detector, "set_confidence_threshold", None)
        if callable(set_conf):
            set_conf(session.confidence_threshold)

        source = self._build_source(session)
        pipeline_cfg = PipelineConfig(
            device=self._device_preference,
            confidence_threshold=session.confidence_threshold,
            min_track_frames=self._min_track_frames,
        )
        evidence_writer = self._evidence_writer_factory(self._evidence_dir_for_session(session.id))
        pipeline = VisionPipeline(
            self._detector,
            session_id=str(session.id),
            pipeline_config=pipeline_cfg,
            evidence_writer=evidence_writer,
        )

        try:
            summary = pipeline.run(
                source,
                on_frame=on_frame,
                should_stop=should_stop,
            )
        finally:
            self._release_cuda_cache()

        return VisionExecutionResult(
            session_id=session.id,
            source_type=summary.source_type.value,
            frames_processed=summary.total_frames,
            frames_with_detections=summary.frames_with_detections,
            total_detections=summary.total_detections,
            avg_fps=summary.metrics.avg_fps,
            avg_inference_ms=summary.metrics.avg_inference_ms,
            avg_total_ms=summary.metrics.avg_total_ms,
            cancelled=summary.interrupted,
            device=self.device,
            events=summary.emitted_events,
            evidence_root=summary.evidence_root,
        )

    def discard_input(self, relative_path: str | None) -> bool:
        """Delete a processed upload; evidence frames are kept separately."""
        if not relative_path:
            return False
        try:
            return self._storage.delete_file(relative_path)
        except (OSError, ValueError):
            return False

    def close(self) -> None:
        """Unload model weights and release any GPU/vision resources."""
        self._detector.close()
