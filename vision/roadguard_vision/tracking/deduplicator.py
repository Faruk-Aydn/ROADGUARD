"""Session-scoped event deduplication for ByteTrack-tracked road damage detections."""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from roadguard_vision.types import DamageEvent, Detection, FramePacket, TrackedDetection


class DeduplicatorConfig(BaseModel):
    """Configurable confirmation and expiry thresholds for track deduplication."""

    min_track_frames: int = Field(default=3, ge=1, le=60)
    max_missing_frames: int = Field(default=30, ge=1, le=600)


@dataclass(frozen=True, slots=True)
class DeduplicatorSummary:
    """Summary counts produced when a deduplication session is finalized."""

    emitted_event_count: int
    discarded_unconfirmed_count: int
    skipped_untracked_count: int


@dataclass(slots=True)
class _TrackState:
    hit_count: int
    emitted: bool
    last_seen_frame: int
    best_detection: Detection
    best_packet: FramePacket


class EventDeduplicator:
    """Converts consecutive tracked detections within a session into unique DamageEvents.

    ByteTrack IDs are treated strictly as temporary per-session correlation keys,
    never as global or cross-session permanent identifiers.
    """

    def __init__(
        self,
        session_id: str | int,
        config: DeduplicatorConfig | None = None,
    ) -> None:
        normalized_session = str(session_id).strip()
        if not normalized_session:
            raise ValueError("session_id must be a non-empty identifier.")
        self._session_id = normalized_session
        self._config = config or DeduplicatorConfig()
        self._tracks: dict[int, _TrackState] = {}
        self._occurrences: dict[int, int] = {}
        self._emitted_event_count = 0
        self._discarded_unconfirmed_count = 0
        self._skipped_untracked_count = 0

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)

    @property
    def emitted_event_count(self) -> int:
        return self._emitted_event_count

    @property
    def discarded_unconfirmed_count(self) -> int:
        return self._discarded_unconfirmed_count

    @property
    def skipped_untracked_count(self) -> int:
        return self._skipped_untracked_count

    def _prune_expired(self, current_frame_index: int) -> None:
        expired = [
            tid
            for tid, state in self._tracks.items()
            if current_frame_index - state.last_seen_frame > self._config.max_missing_frames
        ]
        for tid in expired:
            if not self._tracks[tid].emitted:
                self._discarded_unconfirmed_count += 1
            del self._tracks[tid]

    def process(
        self,
        packet: FramePacket,
        tracked: Sequence[TrackedDetection],
    ) -> list[DamageEvent]:
        """Correlate tracked detections on `packet` and emit newly confirmed DamageEvents."""
        self._prune_expired(packet.frame_index)
        emitted_events: list[DamageEvent] = []

        for item in tracked:
            track_id = getattr(item, "track_id", None)
            if track_id is None or track_id < 0:
                self._skipped_untracked_count += 1
                continue

            state = self._tracks.get(track_id)
            if state is None:
                state = _TrackState(
                    hit_count=1,
                    emitted=False,
                    last_seen_frame=packet.frame_index,
                    best_detection=item.detection,
                    best_packet=packet,
                )
                self._tracks[track_id] = state
            else:
                state.hit_count += 1
                state.last_seen_frame = packet.frame_index
                if item.detection.confidence > state.best_detection.confidence:
                    state.best_detection = item.detection
                    state.best_packet = packet

            if not state.emitted and state.hit_count >= self._config.min_track_frames:
                state.emitted = True
                occ = self._occurrences.get(track_id, 0) + 1
                self._occurrences[track_id] = occ
                event_key = (
                    f"s{self._session_id}-t{track_id}"
                    if occ == 1
                    else f"s{self._session_id}-t{track_id}-o{occ}"
                )

                best_pkt = state.best_packet
                best_det = state.best_detection
                frame_height, frame_width = best_pkt.image.shape[:2]

                event = DamageEvent(
                    event_key=event_key,
                    track_id=track_id,
                    damage_type=best_det.damage_type,
                    raw_class_name=best_det.raw_class_name,
                    confidence=best_det.confidence,
                    bbox=best_det.bbox,
                    frame_width=int(frame_width),
                    frame_height=int(frame_height),
                    detected_at_utc=best_pkt.captured_at_utc,
                    source_type=best_pkt.source_type,
                    source_name=best_pkt.source_name,
                    video_position_ms=best_pkt.video_position_ms,
                    latitude=best_pkt.latitude,
                    longitude=best_pkt.longitude,
                )
                self._emitted_event_count += 1
                emitted_events.append(event)

        return emitted_events

    def finalize(self) -> DeduplicatorSummary:
        """Close the deduplication session and discard unconfirmed active tracks."""
        for state in self._tracks.values():
            if not state.emitted:
                self._discarded_unconfirmed_count += 1
        self._tracks.clear()
        return DeduplicatorSummary(
            emitted_event_count=self._emitted_event_count,
            discarded_unconfirmed_count=self._discarded_unconfirmed_count,
            skipped_untracked_count=self._skipped_untracked_count,
        )

    def reset(self) -> None:
        """Clear all per-session correlation state."""
        self._tracks.clear()
        self._occurrences.clear()
        self._emitted_event_count = 0
        self._discarded_unconfirmed_count = 0
        self._skipped_untracked_count = 0
