"""Video replay tool and raw-score probe on a small synthetic video with fake detectors."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.fusion import load_fusion_config
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection

from scripts.model_evaluation import probe_raw_scores as probe
from scripts.model_evaluation import replay_video as rv

REPO = Path(__file__).resolve().parents[3]
FPS = 10.0


def _write_video(
    path: Path, frames: int = 30, size: tuple[int, int] = (96, 64)
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 7) % 255, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


class _ScriptedDetector(BaseDetector):
    """Per processed frame: pothole track 1 @0.5 on frames 5-12, alligator track 2 @0.25 on 0-9."""

    def __init__(self) -> None:
        self._loaded = False
        self._frame = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def model_names(self) -> dict[int, str]:
        return {0: "alligator_crack", 1: "pothole"}

    def load(self) -> None:
        self._loaded = True

    def set_confidence_threshold(self, value: float) -> None:
        pass

    def detect(self, image: Any) -> list[Detection]:
        return []

    def track(self, image: Any) -> list[TrackedDetection]:
        i = self._frame
        self._frame += 1
        out = []
        if 5 <= i <= 12:
            det = Detection(
                1, "pothole", DamageType.POTHOLE, 0.5, BoundingBox(10, 30, 8, 4)
            )
            out.append(TrackedDetection(1, det))
        if i <= 9:
            det = Detection(
                0, "alligator_crack", DamageType.CRACK, 0.25, BoundingBox(1, 1, 5, 5)
            )
            out.append(TrackedDetection(2, det))
        return out

    def reset_tracker(self) -> None:
        self._frame = 0

    def close(self) -> None:
        self._loaded = False


def test_keep_frame_indices_step_and_target_fps() -> None:
    assert rv.keep_frame_indices(10, 15.0, step=3) == [0, 3, 6, 9]
    kept = rv.keep_frame_indices(30, 15.0, target_fps=14.0)
    assert 27 <= len(kept) <= 29 and kept[0] == 0
    assert rv.keep_frame_indices(5, 15.0, target_fps=30.0) == [0, 1, 2, 3, 4]


def test_replay_reports_events_windows_and_annotated_video(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "drive.avi")
    out_video = tmp_path / "annotated.mp4"
    result = rv.replay(
        video,
        _ScriptedDetector(),
        min_track_frames=3,
        warmup_frames=0,
        windows=[(0.5, 1.0)],
        annotated_out=out_video,
    )
    assert result["processed_frames"] == 30
    assert result["offline_matches_pipeline"] is True
    assert result["counts"] == {"alligator_crack": 1, "pothole": 1}
    pothole = next(e for e in result["events"] if e["class"] == "pothole")
    assert pothole["first_seen_s"] == 0.5 and pothole["last_seen_s"] == 1.2
    assert pothole["confirmed_s"] == 0.7 and pothole["hits"] == 8
    assert pothole["bbox_xywh"] == [10, 30, 8, 4]
    window = result["windows"][0]["classes"]
    assert window["pothole"] == {"frames": 6, "max_confidence": 0.5, "events": 1}
    assert result["speed"]["pipeline_avg_fps"] > 0
    assert out_video.is_file() and out_video.stat().st_size > 0

    rows = rv.sweep(
        result["log"],
        min_track_frames=[3, 10],
        class_grid={"alligator_crack": [0.2, 0.3]},
        windows=[(0.5, 1.0)],
        frame_size=(96, 64),
    )
    by_key = {
        (r["min_track_frames"], r["class_thresholds"]["alligator_crack"]): r
        for r in rows
    }
    assert by_key[(3, 0.2)]["counts"] == {"alligator_crack": 1, "pothole": 1}
    assert by_key[(3, 0.3)]["counts"] == {"pothole": 1}  # alligator 0.25 < 0.30
    assert by_key[(10, 0.2)]["counts"] == {
        "alligator_crack": 1
    }  # pothole has 8 hits only
    assert by_key[(3, 0.2)]["pothole_events_s"] == [[0.5, 1.2, 0.5]]


def test_replay_frame_step_renumbers_frames_like_live(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "drive.avi")
    result = rv.replay(video, _ScriptedDetector(), frame_step=2, warmup_frames=0)
    assert result["processed_frames"] == 15
    pothole = next(e for e in result["events"] if e["class"] == "pothole")
    # Processed frames 5..12 are source frames 10..24 -> seconds 1.0..2.4.
    assert (pothole["first_seen_s"], pothole["last_seen_s"]) == (1.0, 2.4)


def test_apply_overrides_targets_members_and_classes() -> None:
    base = load_fusion_config(REPO / "vision/configs/fusion_v1.yaml")
    cfg = rv.apply_overrides(
        base,
        member_threshold={"pothole-specialist-p1": "0.10"},
        class_threshold={"alligator_crack": "0.30"},
        member_roi={"pothole-specialist-p1": "0.55:0.80:960"},
        member_tracker={
            "pothole-specialist-p1": "vision/configs/bytetrack_lowconf.yaml"
        },
    )
    by_name = {m.name: m for m in cfg.members}
    assert by_name["cracks-baseline"].class_min_confidence == {"alligator_crack": 0.30}
    p1 = by_name["pothole-specialist-p1"]
    assert p1.min_confidence == 0.10
    assert (p1.roi.top, p1.roi.bottom, p1.roi.imgsz) == (0.55, 0.80, 960)
    assert p1.tracker == "vision/configs/bytetrack_lowconf.yaml"
    with pytest.raises(ValueError, match="Unknown fusion member"):
        rv.apply_overrides(
            base,
            member_threshold={"nope": "0.1"},
            class_threshold={},
            member_roi={},
            member_tracker={},
        )


class _ProbeModel:
    def __init__(self) -> None:
        self.names = {0: "pothole"}

    def predict(self, **kw: Any) -> list[Any]:
        img = kw["source"]
        h = img.shape[0]

        class _B:
            # One box at the bottom of the input; its full-frame y depends on the crop offset.
            xyxy = np.array([[40.0, h - 10.0, 60.0, h - 2.0]])
            conf = np.array([0.12])
            cls = np.array([0.0])

            def __len__(self) -> int:
                return 1

        class _R:
            boxes = _B()

        return [_R()]


def test_probe_reports_scores_inside_zone_for_band_and_full_modes(
    tmp_path: Path,
) -> None:
    video = _write_video(tmp_path / "drive.avi", frames=12)
    modes = [
        probe.InputMode.parse("full:640"),
        probe.InputMode.parse("band:0.25:0.75:960"),
    ]
    out = probe.probe(
        video,
        tmp_path / "unused.pt",
        REPO / "vision/configs/model_classes_p1.yaml",
        modes,
        start_s=0.0,
        end_s=0.5,
        zone=(30, 40, 70, 64),
        target_class="pothole",
        conf=0.05,
        device="cpu",
        model=_ProbeModel(),
    )
    full = out["modes"]["full:640"]["summary"]
    band = out["modes"]["band:0.25:0.75:960"]["summary"]
    assert full["frames"] == 6 and full["frames_with_zone_box"] == 6
    assert full["zone_max_score"] == 0.12 and full["frames_at_or_above"]["0.15"] == 0
    # Band rows 16..48: box centre y = 16 + 26 = 42 -> inside the zone after the offset.
    assert band["frames_with_zone_box"] == 6
    frame0 = out["modes"]["band:0.25:0.75:960"]["frames"][0]["zone_boxes"][0]["xyxy"]
    assert frame0 == [40, 38, 60, 46]
    json.dumps(out)  # serialisable report
    with pytest.raises(ValueError):
        probe.InputMode.parse("band:0.5")
