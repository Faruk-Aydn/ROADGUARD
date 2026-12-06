"""Transactional, idempotent PostgreSQL persistence for RoadGuard vision events and evidence."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from roadguard_vision.pipeline.pipeline import RecordedEvent
from roadguard_vision.types import DamageEvent
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.analysis_session import AnalysisSession
from app.models.detection import Detection
from app.models.detection_status_history import DetectionStatusHistory
from app.models.enums import (
    DamageType,
    DetectionStatus,
    SourceType,
    StatusHistoryEntryType,
)
from app.models.evidence import Evidence
from app.services.geo import count_nearby_detections
from app.services.gps_track import location_at
from app.services.live_gps import Fix, load_fixes, locate
from app.services.priority_service import PriorityResult, PriorityService
from app.services.storage_service import StorageService
from app.services.stream_url import STREAM_PREFIX
from app.services.vision_adapter import VisionExecutionResult

logger = logging.getLogger(__name__)


def _event_location(
    event: DamageEvent,
    session: AnalysisSession,
    live_fixes: list[Fix] | None = None,
    stream_delay_s: float = 0.0,
) -> tuple[float | None, float | None]:
    """Prefer per-frame GPS from the vision event; fall back to the session-level location."""
    if event.latitude is not None and event.longitude is not None:
        return event.latitude, event.longitude
    if live_fixes:
        # In-vehicle camera: phone GPS at the moment of detection. Frames of a remote phone
        # stream reach the worker `stream_delay_s` after capture; GPS uses phone time.
        delay = stream_delay_s if (session.source_name or "").startswith(STREAM_PREFIX) else 0.0
        located = locate(live_fixes, event.detected_at_utc - timedelta(seconds=delay))
        if located is not None:
            return located
    if session.gps_track:
        # Per-frame position from the GPX track; never fall back to a single session point.
        if event.video_position_ms is None:
            return None, None
        located = location_at(session.gps_track, event.video_position_ms / 1000.0)
        return located if located is not None else (None, None)
    return session.latitude, session.longitude


@dataclass(frozen=True, slots=True)
class PersistenceResult:
    """Summary of persisted, duplicate, and mismatched detection events."""

    inserted_count: int
    duplicate_count: int
    mismatched_duplicate_count: int
    detection_ids: tuple[int, ...]


def _is_canonical_match(existing: Detection, payload: dict[str, Any]) -> bool:
    return (
        existing.session_id == payload["session_id"]
        and existing.damage_type == payload["damage_type"]
        and existing.raw_class_name == payload["raw_class_name"]
        and existing.track_id == payload["track_id"]
        and existing.source_type == payload["source_type"]
        and existing.bbox_x == payload["bbox_x"]
        and existing.bbox_y == payload["bbox_y"]
        and existing.bbox_width == payload["bbox_width"]
        and existing.bbox_height == payload["bbox_height"]
    )


def _chunked(items: tuple[RecordedEvent, ...], size: int) -> Iterable[tuple[RecordedEvent, ...]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class DetectionPersistenceService:
    """Maps VisionExecutionResult events to PostgreSQL rows idempotently and safely."""

    def __init__(
        self,
        storage_service: StorageService,
        priority_service: PriorityService,
        *,
        batch_size: int = 50,
        stream_delay_s: float = 0.0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self._stream_delay_s = max(0.0, stream_delay_s)
        self._storage = storage_service
        self._priority = priority_service
        self._batch_size = batch_size

    def _resolve_evidence_paths(
        self,
        recorded: RecordedEvent,
        evidence_root: Path,
    ) -> tuple[str, str, str]:
        if recorded.evidence is None:
            raise AppError(
                status_code=500,
                code="MISSING_EVIDENCE_METADATA",
                message=f"Olay '{recorded.event.event_key}' için kanıt yolları üretilmedi.",
            )

        resolved_evidence_root = evidence_root.resolve()
        if not resolved_evidence_root.is_relative_to(self._storage.storage_root):
            raise AppError(
                status_code=400,
                code="INVALID_STORAGE_PATH",
                message="Kanıt kök dizini depolama kök dizini dışında olamaz.",
            )

        storage_rel_paths: list[str] = []
        raw_rels = (
            recorded.evidence.original_rel_path,
            recorded.evidence.annotated_rel_path,
            recorded.evidence.thumbnail_rel_path,
        )
        for rel in raw_rels:
            if not rel or "\x00" in rel or "\\" in rel:
                raise AppError(
                    status_code=400,
                    code="INVALID_STORAGE_PATH",
                    message=f"Geçersiz kanıt göreli yolu: {rel!r}",
                )
            rel_obj = Path(rel)
            if rel_obj.is_absolute() or ".." in rel_obj.parts:
                raise AppError(
                    status_code=400,
                    code="INVALID_STORAGE_PATH",
                    message=f"Kanıt yolunda traversal girişimi reddedildi: {rel!r}",
                )

            candidate = (resolved_evidence_root / rel_obj).resolve()
            if not candidate.is_relative_to(resolved_evidence_root):
                raise AppError(
                    status_code=400,
                    code="INVALID_STORAGE_PATH",
                    message="Kanıt dosyası oturum kanıt dizininin dışına çıkamaz.",
                )
            if not candidate.is_file():
                raise AppError(
                    status_code=500,
                    code="MISSING_EVIDENCE_FILE",
                    message=f"Kanıt dosyası diskte bulunamadı: {rel}",
                )

            storage_rel = candidate.relative_to(self._storage.storage_root).as_posix()
            # Re-verify through StorageService to keep a single canonical path policy.
            self._storage.resolve_relative_path(storage_rel)
            storage_rel_paths.append(storage_rel)

        return storage_rel_paths[0], storage_rel_paths[1], storage_rel_paths[2]

    def _map_event_to_detection_values(
        self,
        event: DamageEvent,
        session: AnalysisSession,
        priority: PriorityResult,
        location: tuple[float | None, float | None] | None = None,
    ) -> dict[str, Any]:
        event_key = event.event_key.strip()
        if not event_key or len(event_key) > 128:
            raise ValueError(f"Geçersiz event_key uzunluğu: {event.event_key!r}")

        if location is None:
            location = _event_location(event, session)
        mapped_damage = DamageType(event.damage_type.value).value
        mapped_source = SourceType(event.source_type.value).value

        if event.bbox.width <= 0 or event.bbox.height <= 0:
            raise ValueError("Bounding box boyutları pozitif olmalıdır.")
        if event.frame_width <= 0 or event.frame_height <= 0:
            raise ValueError("Kare boyutları pozitif olmalıdır.")
        if not (0.0 <= event.confidence <= 1.0):
            raise ValueError("Confidence değeri [0.0, 1.0] aralığında olmalıdır.")

        return {
            "event_key": event_key,
            "session_id": session.id,
            "track_id": event.track_id,
            "damage_type": mapped_damage,
            "raw_class_name": event.raw_class_name[:64],
            "confidence": float(event.confidence),
            "priority_score": priority.score,
            "priority_level": priority.level.value,
            "priority_breakdown": priority.breakdown,
            "bbox_x": int(event.bbox.x),
            "bbox_y": int(event.bbox.y),
            "bbox_width": int(event.bbox.width),
            "bbox_height": int(event.bbox.height),
            "frame_width": int(event.frame_width),
            "frame_height": int(event.frame_height),
            "video_position_ms": event.video_position_ms,
            "latitude": location[0],
            "longitude": location[1],
            "detected_at": event.detected_at_utc,
            "source_type": mapped_source,
            # User-facing upload name (session); the event carries the storage file name.
            "source_name": (session.source_name or event.source_name)[:255],
            "model_version_id": session.model_version_id,
            "status": DetectionStatus.PENDING.value,
        }

    def cleanup_unreferenced_files(
        self,
        db: Session,
        candidate_rel_paths: Iterable[str],
    ) -> int:
        """Delete unreferenced files on disk after a rollback without touching active rows."""
        deleted = 0
        seen: set[str] = set()
        for rel_path in candidate_rel_paths:
            if rel_path in seen:
                continue
            seen.add(rel_path)

            in_use = db.execute(
                select(Evidence.id)
                .where(
                    (Evidence.original_image_path == rel_path)
                    | (Evidence.annotated_image_path == rel_path)
                    | (Evidence.thumbnail_path == rel_path)
                )
                .limit(1)
            ).scalar_one_or_none()
            if in_use is not None:
                logger.info(
                    "Skipping cleanup of evidence file still referenced in DB: %s",
                    rel_path,
                )
                continue

            try:
                if self._storage.delete_file(rel_path):
                    deleted += 1
            except AppError:
                logger.warning("Skipped invalid path during evidence cleanup: %s", rel_path)
        return deleted

    def persist_execution_result(
        self,
        db: Session,
        session: AnalysisSession,
        result: VisionExecutionResult,
        *,
        commit: bool = True,
        cleanup_on_failure: bool = True,
    ) -> PersistenceResult:
        """Persist VisionExecutionResult events idempotently within a single transaction."""
        if result.session_id != session.id:
            raise ValueError(
                f"Session mismatch: session.id={session.id} != "
                f"result.session_id={result.session_id}"
            )

        if not result.events:
            return PersistenceResult(
                inserted_count=0,
                duplicate_count=0,
                mismatched_duplicate_count=0,
                detection_ids=(),
            )

        evidence_root = result.evidence_root or (
            self._storage.storage_root / "evidence" / f"s{session.id}"
        )

        inserted_ids: list[int] = []
        duplicate_count = 0
        mismatched_duplicate_count = 0
        candidate_files_for_cleanup: list[str] = []

        live_fixes: list[Fix] = []
        if session.source_type == SourceType.CAMERA.value:
            times = [r.event.detected_at_utc for r in result.events]
            delay = timedelta(seconds=self._stream_delay_s)
            live_fixes = load_fixes(db, min(times) - delay, max(times))

        try:
            for batch in _chunked(result.events, self._batch_size):
                for recorded in batch:
                    event = recorded.event
                    orig_rel, ann_rel, thumb_rel = self._resolve_evidence_paths(
                        recorded,
                        evidence_root,
                    )
                    latitude, longitude = _event_location(
                        event, session, live_fixes, self._stream_delay_s
                    )
                    recurrence_count = None
                    if latitude is not None and longitude is not None:
                        rec_cfg = self._priority.config.recurrence
                        recurrence_count = count_nearby_detections(
                            db,
                            latitude=latitude,
                            longitude=longitude,
                            radius_m=float(rec_cfg.radius_m),
                            window_days=int(rec_cfg.window_days),
                            reference_time=event.detected_at_utc,
                            exclude_session_id=session.id,
                        )
                    priority = self._priority.calculate(
                        recurrence_count=recurrence_count,
                        raw_class_name=event.raw_class_name,
                        damage_type=event.damage_type.value,
                        confidence=event.confidence,
                        bbox_width=event.bbox.width,
                        bbox_height=event.bbox.height,
                        frame_width=event.frame_width,
                        frame_height=event.frame_height,
                    )
                    values = self._map_event_to_detection_values(
                        event, session, priority, (latitude, longitude)
                    )

                    insert_stmt = (
                        pg_insert(Detection)
                        .values(**values)
                        .on_conflict_do_nothing(index_elements=["event_key"])
                        .returning(Detection.id)
                    )
                    inserted_id = db.execute(insert_stmt).scalar_one_or_none()

                    if inserted_id is None:
                        duplicate_count += 1
                        existing = db.execute(
                            select(Detection).where(Detection.event_key == values["event_key"])
                        ).scalar_one_or_none()
                        if existing is not None and not _is_canonical_match(existing, values):
                            mismatched_duplicate_count += 1
                            logger.warning(
                                "Duplicate event_key with differing payload skipped: "
                                "event_key=%s existing_id=%s new_session_id=%s",
                                values["event_key"],
                                existing.id,
                                session.id,
                            )
                        continue

                    candidate_files_for_cleanup.extend((orig_rel, ann_rel, thumb_rel))
                    db.add(
                        Evidence(
                            detection_id=inserted_id,
                            original_image_path=orig_rel,
                            annotated_image_path=ann_rel,
                            thumbnail_path=thumb_rel,
                        )
                    )
                    db.add(
                        DetectionStatusHistory(
                            detection_id=inserted_id,
                            entry_type=StatusHistoryEntryType.STATUS_CHANGE.value,
                            old_status=None,
                            new_status=DetectionStatus.PENDING.value,
                            changed_by=None,
                            description="Sistem tarafından otomatik tespit oluşturuldu.",
                        )
                    )
                    inserted_ids.append(inserted_id)

                db.flush()

            if commit:
                db.commit()
        except Exception:
            db.rollback()
            if cleanup_on_failure and candidate_files_for_cleanup:
                self.cleanup_unreferenced_files(db, candidate_files_for_cleanup)
            raise

        return PersistenceResult(
            inserted_count=len(inserted_ids),
            duplicate_count=duplicate_count,
            mismatched_duplicate_count=mismatched_duplicate_count,
            detection_ids=tuple(inserted_ids),
        )
