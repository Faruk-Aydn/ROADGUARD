"""End-to-end computer vision pipeline orchestration for RoadGuard."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from roadguard_vision.config import PipelineConfig
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.pipeline.annotator import FrameAnnotator
from roadguard_vision.pipeline.metrics import MetricsSummary, MetricsTracker
from roadguard_vision.sources.base import FrameSource
from roadguard_vision.storage.evidence_writer import EvidencePaths, EvidenceWriter
from roadguard_vision.tracking.deduplicator import (
    DeduplicatorConfig,
    DeduplicatorSummary,
    EventDeduplicator,
)
from roadguard_vision.types import (
    DamageEvent,
    Detection,
    FramePacket,
    FrameResult,
    SourceType,
    TrackedDetection,
)


@dataclass(frozen=True, slots=True)
class RecordedEvent:
    """Emitted road damage event paired with optional saved evidence paths."""

    event: DamageEvent
    evidence: EvidencePaths | None = None


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Measured execution summary returned when a VisionPipeline run finishes."""

    session_id: str
    source_type: SourceType
    source_name: str
    total_frames: int
    frames_with_detections: int
    total_detections: int
    emitted_events: tuple[RecordedEvent, ...]
    metrics: MetricsSummary
    deduplication: DeduplicatorSummary | None
    interrupted: bool = False
    evidence_root: Path | None = None


def _default_session_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid4().hex[:6]}"


def _build_single_image_events(
    session_id: str,
    packet: FramePacket,
    detections: list[Detection],
) -> list[DamageEvent]:
    frame_height, frame_width = packet.image.shape[:2]
    events: list[DamageEvent] = []
    for det_index, det in enumerate(detections):
        events.append(
            DamageEvent(
                event_key=f"s{session_id}-f{packet.frame_index}-d{det_index}",
                track_id=None,
                damage_type=det.damage_type,
                raw_class_name=det.raw_class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                frame_width=int(frame_width),
                frame_height=int(frame_height),
                detected_at_utc=packet.captured_at_utc,
                source_type=packet.source_type,
                source_name=packet.source_name,
                video_position_ms=packet.video_position_ms,
                latitude=packet.latitude,
                longitude=packet.longitude,
            )
        )
    return events


class VisionPipeline:
    """Coordinates frame acquisition, YOLO detection/tracking, deduplication, and evidence."""

    def __init__(
        self,
        detector: BaseDetector,
        *,
        session_id: str | None = None,
        pipeline_config: PipelineConfig | None = None,
        deduplicator_config: DeduplicatorConfig | None = None,
        annotator: FrameAnnotator | None = None,
        evidence_writer: EvidenceWriter | None = None,
    ) -> None:
        if session_id is None:
            normalized_session = _default_session_id()
        else:
            normalized_session = str(session_id).strip()
            if not normalized_session:
                raise ValueError("session_id must be a non-empty identifier.")

        self._detector = detector
        self._session_id = normalized_session
        self._pipeline_config = pipeline_config or PipelineConfig()
        self._dedup_config = deduplicator_config or DeduplicatorConfig(
            min_track_frames=self._pipeline_config.min_track_frames
        )
        self._annotator = annotator or FrameAnnotator()
        self._evidence_writer = evidence_writer

    @property
    def session_id(self) -> str:
        return self._session_id

    def run(
        self,
        source: FrameSource,
        *,
        max_frames: int | None = None,
        on_frame: Callable[[FrameResult], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> PipelineSummary:
        """Process frames from `source` until EOF, `max_frames`, `should_stop`, or interrupt."""
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be >= 1.")

        if not self._detector.is_loaded:
            self._detector.load()

        device_label = self._detector.device or self._pipeline_config.device
        metrics_tracker = MetricsTracker(device=device_label)

        use_tracking = source.source_type != SourceType.IMAGE
        deduplicator: EventDeduplicator | None = None
        if use_tracking:
            self._detector.reset_tracker()
            deduplicator = EventDeduplicator(self._session_id, self._dedup_config)

        total_frames = 0
        frames_with_detections = 0
        total_detections = 0
        recorded_events: list[RecordedEvent] = []
        interrupted = False

        try:
            with source:
                while True:
                    if max_frames is not None and total_frames >= max_frames:
                        break
                    if should_stop is not None and should_stop():
                        break

                    packet = source.read()
                    if packet is None:
                        break

                    frame_start_ts = metrics_tracker.start_frame()
                    infer_start_ts = metrics_tracker.measure_inference_start()

                    detections_tuple: tuple[Detection | TrackedDetection, ...]
                    if packet.source_type == SourceType.IMAGE:
                        image_detections = self._detector.detect(packet.image)
                        inference_ms = metrics_tracker.measure_inference_end(infer_start_ts)
                        detections_tuple = tuple(image_detections)
                        new_events = _build_single_image_events(
                            self._session_id,
                            packet,
                            image_detections,
                        )
                    else:
                        assert deduplicator is not None
                        tracked_detections = self._detector.track(packet.image)
                        inference_ms = metrics_tracker.measure_inference_end(infer_start_ts)
                        detections_tuple = tuple(tracked_detections)
                        new_events = deduplicator.process(packet, tracked_detections)

                    frame_metrics = metrics_tracker.end_frame(
                        packet.frame_index,
                        frame_start_ts,
                        inference_ms,
                    )
                    annotated_image = self._annotator.annotate(
                        packet.image,
                        detections_tuple,
                        metrics=frame_metrics,
                    )

                    frame_records: list[RecordedEvent] = []
                    for event in new_events:
                        evidence = (
                            self._evidence_writer.write(
                                event.event_key,
                                packet.image,
                                annotated_image,
                                captured_at_utc=event.detected_at_utc,
                            )
                            if self._evidence_writer is not None
                            else None
                        )
                        record = RecordedEvent(event=event, evidence=evidence)
                        recorded_events.append(record)
                        frame_records.append(record)

                    total_frames += 1
                    det_count = len(detections_tuple)
                    total_detections += det_count
                    if det_count > 0:
                        frames_with_detections += 1

                    frame_result = FrameResult(
                        packet=packet,
                        detections=detections_tuple,
                        metrics=frame_metrics,
                        new_events=tuple(new_events),
                        annotated_image=annotated_image,
                        new_records=tuple(frame_records),
                    )
                    if on_frame is not None:
                        on_frame(frame_result)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            dedup_summary = deduplicator.finalize() if deduplicator is not None else None

        return PipelineSummary(
            session_id=self._session_id,
            source_type=source.source_type,
            source_name=source.source_name,
            total_frames=total_frames,
            frames_with_detections=frames_with_detections,
            total_detections=total_detections,
            emitted_events=tuple(recorded_events),
            metrics=metrics_tracker.summary(),
            deduplication=dedup_summary,
            interrupted=interrupted,
            evidence_root=self._evidence_writer.root_dir if self._evidence_writer else None,
        )
