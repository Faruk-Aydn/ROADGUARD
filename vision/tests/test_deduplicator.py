"""Tests for session-scoped EventDeduplicator and boundary conditions."""

from datetime import UTC, datetime

import numpy as np
import pytest

from roadguard_vision.tracking import DeduplicatorConfig, EventDeduplicator
from roadguard_vision.types import (
    BoundingBox,
    DamageType,
    Detection,
    FramePacket,
    SourceType,
    TrackedDetection,
)


def _packet(frame_index: int) -> FramePacket:
    return FramePacket(
        frame_index=frame_index,
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        source_type=SourceType.VIDEO,
        source_name="road.mp4",
        captured_at_utc=datetime(2026, 11, 30, 18, 0, frame_index % 60, tzinfo=UTC),
        video_position_ms=frame_index * 33,
    )


def _tracked(
    track_id: int,
    *,
    confidence: float = 0.8,
    damage_type: DamageType = DamageType.POTHOLE,
    raw_class_name: str = "pothole",
) -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            class_id=3 if damage_type == DamageType.POTHOLE else 0,
            raw_class_name=raw_class_name,
            damage_type=damage_type,
            confidence=confidence,
            bbox=BoundingBox(x=100, y=120, width=80, height=60),
        ),
    )


def test_correlates_consecutive_frames_into_single_best_confidence_event() -> None:
    dedup = EventDeduplicator("10", DeduplicatorConfig(min_track_frames=3, max_missing_frames=10))
    confs = [0.62, 0.91, 0.74, 0.85, 0.79, 0.70]
    all_events = []

    for idx, conf in enumerate(confs):
        all_events.extend(dedup.process(_packet(idx), [_tracked(5, confidence=conf)]))

    assert len(all_events) == 1
    ev = all_events[0]
    assert ev.event_key == "s10-t5"
    assert ev.track_id == 5
    assert ev.confidence == pytest.approx(0.91)
    assert ev.frame_width == 640 and ev.frame_height == 480
    assert ev.latitude is None and ev.longitude is None
    assert dedup.emitted_event_count == 1


def test_short_noise_below_min_frames_does_not_emit() -> None:
    dedup = EventDeduplicator("1", DeduplicatorConfig(min_track_frames=3))
    assert dedup.process(_packet(0), [_tracked(2)]) == []
    assert dedup.process(_packet(1), [_tracked(2)]) == []
    assert dedup.emitted_event_count == 0


def test_different_track_ids_are_never_merged() -> None:
    dedup = EventDeduplicator("1", DeduplicatorConfig(min_track_frames=2))
    events = []
    for idx in range(3):
        events.extend(
            dedup.process(
                _packet(idx),
                [
                    _tracked(1, damage_type=DamageType.POTHOLE, raw_class_name="pothole"),
                    _tracked(2, damage_type=DamageType.CRACK, raw_class_name="longitudinal_crack"),
                ],
            )
        )

    assert len(events) == 2
    assert {e.event_key for e in events} == {"s1-t1", "s1-t2"}


def test_skips_missing_or_negative_track_ids_without_fabricating() -> None:
    dedup = EventDeduplicator("1", DeduplicatorConfig(min_track_frames=1))
    bad_none = TrackedDetection(track_id=None, detection=_tracked(1).detection)  # type: ignore[arg-type]
    bad_neg = _tracked(-1)

    events = dedup.process(_packet(0), [bad_none, bad_neg, _tracked(7)])
    assert len(events) == 1
    assert events[0].track_id == 7
    assert dedup.skipped_untracked_count == 2


def test_sessions_are_isolated() -> None:
    d1 = EventDeduplicator("100", DeduplicatorConfig(min_track_frames=2))
    d2 = EventDeduplicator("200", DeduplicatorConfig(min_track_frames=2))

    ev1 = []
    ev2 = []
    for idx in range(2):
        ev1.extend(d1.process(_packet(idx), [_tracked(1)]))
        ev2.extend(d2.process(_packet(idx), [_tracked(1)]))

    assert len(ev1) == 1 and len(ev2) == 1
    assert ev1[0].event_key == "s100-t1"
    assert ev2[0].event_key == "s200-t1"


def test_short_disappearance_keeps_single_event_and_expiry_allows_new_occurrence() -> None:
    dedup = EventDeduplicator("9", DeduplicatorConfig(min_track_frames=2, max_missing_frames=3))
    events = []
    events.extend(dedup.process(_packet(0), [_tracked(4)]))
    events.extend(dedup.process(_packet(1), [_tracked(4)]))
    assert len(events) == 1

    # Disappears for 2 frames (<= max_missing_frames=3) and reappears at frame 4
    assert dedup.process(_packet(2), []) == []
    assert dedup.process(_packet(3), []) == []
    assert dedup.process(_packet(4), [_tracked(4)]) == []

    # Disappears for 4 frames (> max_missing_frames=3) -> pruned, then reappears
    for idx in range(5, 9):
        dedup.process(_packet(idx), [])
    assert dedup.active_track_count == 0

    dedup.process(_packet(9), [_tracked(4)])
    reoccurred = dedup.process(_packet(10), [_tracked(4)])
    assert len(reoccurred) == 1
    assert reoccurred[0].event_key == "s9-t4-o2"


def test_finalize_discards_unconfirmed_tracks_and_is_idempotent() -> None:
    dedup = EventDeduplicator("55", DeduplicatorConfig(min_track_frames=3, max_missing_frames=10))
    # Track 1 confirms; Track 2 stays unconfirmed (2 hits); Track -1 is untracked
    dedup.process(_packet(0), [_tracked(1), _tracked(2), _tracked(-1)])
    dedup.process(_packet(1), [_tracked(1), _tracked(2)])
    confirmed = dedup.process(_packet(2), [_tracked(1)])
    assert len(confirmed) == 1
    assert dedup.active_track_count == 2

    summary = dedup.finalize()
    assert summary.emitted_event_count == 1
    assert summary.discarded_unconfirmed_count == 1
    assert summary.skipped_untracked_count == 1
    assert dedup.active_track_count == 0
    assert dedup.discarded_unconfirmed_count == 1

    # Idempotent repeated finalize() does not double-count
    summary_again = dedup.finalize()
    assert summary_again == summary
