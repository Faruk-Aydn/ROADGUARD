"""Road-band ROI inference, per-member tracker and per-class thresholds (no real weights)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from roadguard_vision.config import ModelClassesConfig, PipelineConfig, RoiConfig
from roadguard_vision.detectors.fusion import (
    FusionConfig,
    FusionDetector,
    FusionMember,
    load_fusion_config,
)
from roadguard_vision.detectors.yolo_detector import DEFAULT_TRACKER_CONFIG, YoloRoadDamageDetector
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection

REPO = Path(__file__).resolve().parents[2]

POTHOLE_ONLY = ModelClassesConfig.model_validate(
    {
        "model_id": "test/pothole",
        "expected_classes": ["pothole"],
        "mapping": {"pothole": {"damage_type": "POTHOLE", "rdd_code": "D40"}},
        "class_subset": True,
    }
)


class _Boxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], ids: list[int] | None) -> None:
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.zeros(len(conf))
        self.id = None if ids is None else np.array(ids, dtype=float)

    def __len__(self) -> int:
        return len(self.conf)


class _Result:
    def __init__(self, boxes: _Boxes) -> None:
        self.boxes = boxes


class _FakeYolo:
    """Records what the detector feeds Ultralytics and returns boxes in input coordinates."""

    names = {0: "pothole"}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def _answer(self, kw: dict[str, Any], with_ids: bool) -> list[_Result]:
        self.calls.append(kw)
        # One box near the top-left of whatever image the detector passed in.
        return [_Result(_Boxes([[10.0, 4.0, 50.0, 20.0]], [0.6], [3] if with_ids else None))]

    def predict(self, **kw: Any) -> list[_Result]:
        return self._answer(kw, with_ids=False)

    def track(self, **kw: Any) -> list[_Result]:
        return self._answer(kw, with_ids=True)


def _detector(tmp_path: Path, roi: RoiConfig | None) -> tuple[YoloRoadDamageDetector, _FakeYolo]:
    weights = tmp_path / "fake.pt"
    weights.write_bytes(b"not a real model")
    fake = _FakeYolo()
    detector = YoloRoadDamageDetector(
        weights,
        POTHOLE_ONLY,
        PipelineConfig(device="cpu", imgsz=640, roi=roi),
        model_factory=lambda _path: fake,
    )
    detector.load()
    return detector, fake


FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def test_roi_rows_and_validation() -> None:
    roi = RoiConfig(top=0.55, bottom=0.80)
    assert roi.rows(720) == (396, 576)
    assert RoiConfig(top=0.0, bottom=1.0).rows(720) == (0, 720)
    with pytest.raises(ValueError):
        RoiConfig(top=0.6, bottom=0.62)  # thinner than 5 % of the frame
    with pytest.raises(ValueError):
        RoiConfig(top=0.8, bottom=0.5)


def test_track_with_roi_crops_band_and_returns_full_frame_boxes(tmp_path: Path) -> None:
    detector, fake = _detector(tmp_path, RoiConfig(top=0.55, bottom=0.80, imgsz=1280))
    tracked = detector.track(FRAME)

    call = fake.calls[-1]
    assert call["source"].shape == (180, 1280, 3)  # rows 396..576, full width
    assert call["imgsz"] == 1280
    assert np.shares_memory(call["source"], FRAME)  # a view, no copy
    assert len(tracked) == 1
    bbox = tracked[0].detection.bbox
    # Band box (10,4)-(50,20) -> full-frame y shifted by 396; x unchanged.
    assert (bbox.x, bbox.y, bbox.width, bbox.height) == (10, 400, 40, 16)
    assert tracked[0].track_id == 3


def test_roi_imgsz_defaults_to_detector_imgsz(tmp_path: Path) -> None:
    detector, fake = _detector(tmp_path, RoiConfig(top=0.5, bottom=0.8))
    detector.track(FRAME)
    assert fake.calls[-1]["imgsz"] == 640
    assert fake.calls[-1]["source"].shape[0] == 216


def test_roi_off_keeps_full_frame_tracking_unchanged(tmp_path: Path) -> None:
    detector, fake = _detector(tmp_path, None)
    tracked = detector.track(FRAME)
    call = fake.calls[-1]
    assert call["source"] is FRAME
    assert call["imgsz"] == 640
    assert call["tracker"] == str(DEFAULT_TRACKER_CONFIG)
    bbox = tracked[0].detection.bbox
    assert (bbox.x, bbox.y, bbox.width, bbox.height) == (10, 4, 40, 16)


def test_single_image_detect_ignores_roi(tmp_path: Path) -> None:
    detector, fake = _detector(tmp_path, RoiConfig(top=0.55, bottom=0.80, imgsz=1280))
    dets = detector.detect(FRAME)
    assert fake.calls[-1]["source"] is FRAME
    assert fake.calls[-1]["imgsz"] == 640
    assert dets[0].bbox.y == 4


def _member(name: str, classes: list[str], **extra: object) -> dict[str, object]:
    return {
        "name": name,
        "weights": f"models/weights/{name}.pt",
        "classes_config": "vision/configs/model_classes_p1.yaml",
        "use_classes": classes,
        **extra,
    }


def test_fusion_member_roi_tracker_and_class_bars_reach_detectors() -> None:
    config = FusionConfig.model_validate(
        {
            "members": [
                _member(
                    "cracks",
                    ["longitudinal_crack", "alligator_crack"],
                    min_confidence=0.2,
                    class_min_confidence={"alligator_crack": 0.4},
                ),
                _member(
                    "pothole",
                    ["pothole"],
                    roi={"top": 0.55, "bottom": 0.8, "imgsz": 960},
                    tracker="vision/configs/bytetrack_lowconf.yaml",
                ),
            ]
        }
    )
    fusion = FusionDetector.from_config(
        config, base_dir=REPO, pipeline_config=PipelineConfig(device="cpu")
    )
    cracks, pothole = fusion.members
    assert cracks.detector._pipeline_config.roi is None  # noqa: SLF001
    assert cracks.detector._tracker_config_path == DEFAULT_TRACKER_CONFIG  # noqa: SLF001
    assert cracks.class_min_confidence == {"alligator_crack": 0.4}
    assert pothole.detector._pipeline_config.roi == RoiConfig(  # noqa: SLF001
        top=0.55, bottom=0.8, imgsz=960
    )
    assert (
        pothole.detector._tracker_config_path
        == (  # noqa: SLF001
            REPO / "vision/configs/bytetrack_lowconf.yaml"
        ).resolve()
    )


def test_fusion_member_options_are_validated() -> None:
    with pytest.raises(ValueError, match="not in use"):
        FusionConfig.model_validate(
            {"members": [_member("a", ["pothole"], class_min_confidence={"alligator_crack": 0.3})]}
        )
    with pytest.raises(ValueError, match="single_frame_only"):
        FusionConfig.model_validate(
            {
                "members": [
                    _member("a", ["pothole"]),
                    _member(
                        "b",
                        ["pothole"],
                        single_frame_only=True,
                        roi={"top": 0.5, "bottom": 0.8},
                    ),
                ]
            }
        )


def test_production_fusion_config_has_no_roi_or_custom_tracker() -> None:
    config = load_fusion_config(REPO / "vision/configs/fusion_v1.yaml")
    for member in config.members:
        assert member.roi is None
        assert member.tracker is None
        assert member.class_min_confidence == {}


def test_experimental_live_config_validates_and_points_to_existing_files() -> None:
    config = load_fusion_config(REPO / "vision/configs/fusion_exp_p3_roi_lowconf.yaml")
    cracks, pothole = config.members
    assert cracks.class_min_confidence == {"alligator_crack": 0.40}
    assert pothole.roi == RoiConfig(top=0.55, bottom=0.80, imgsz=960)
    assert pothole.single_frame_only is False
    assert (REPO / pothole.tracker).is_file()  # type: ignore[operator]
    assert (REPO / pothole.classes_config).is_file()


def test_fusion_v2_live_config_validates() -> None:
    """fusion_v2: P4 tracks on the wide road band, P3 stays upload-only, cracks gated on paving."""
    config = load_fusion_config(REPO / "vision/configs/fusion_v2.yaml")
    cracks, pothole, closeup = config.members
    assert pothole.use_classes == ["pothole"] and not pothole.single_frame_only
    assert pothole.roi == RoiConfig(top=0.45, bottom=0.90, imgsz=960)
    assert pothole.min_confidence == 0.20 and pothole.tta
    assert (REPO / pothole.tracker).is_file()  # type: ignore[operator]
    p4_classes = ModelClassesConfig.model_validate(
        yaml.safe_load((REPO / pothole.classes_config).read_text(encoding="utf-8"))
    )
    assert p4_classes.weights_sha256 is not None
    assert closeup.single_frame_only and closeup.roi is None
    assert cracks.roi is None and cracks.tracker is None
    gate = config.surface_gate
    assert gate is not None and gate.weights_sha256 is not None
    assert set(gate.suppress_classes) == set(cracks.use_classes)
    assert "pothole" not in gate.suppress_classes


class _Fixed:
    """Fake member detector returning fixed detections (tracked with ids 1..n)."""

    def __init__(self, names: dict[int, str], dets: list[Detection]) -> None:
        self.model_names = names
        self.is_loaded = True
        self.device = "cpu"
        self._dets = dets

    def set_confidence_threshold(self, value: float) -> None:
        pass

    def detect(self, image: Any) -> list[Detection]:
        return list(self._dets)

    def track(self, image: Any) -> list[TrackedDetection]:
        return [TrackedDetection(i + 1, d) for i, d in enumerate(self._dets)]


def _crack(name: str, conf: float) -> Detection:
    return Detection(0, name, DamageType.CRACK, conf, BoundingBox(0, 0, 4, 4))


def test_class_min_confidence_raises_only_that_class() -> None:
    dets = [
        _crack("alligator_crack", 0.25),
        _crack("alligator_crack", 0.45),
        _crack("longitudinal_crack", 0.25),
    ]
    member = FusionMember(
        "cracks",
        _Fixed({0: "longitudinal_crack", 1: "alligator_crack"}, dets),  # type: ignore[arg-type]
        frozenset({"longitudinal_crack", "alligator_crack"}),
        min_confidence=0.2,
        class_min_confidence={"alligator_crack": 0.4},
    )
    fusion = FusionDetector([member])
    kept = sorted((d.raw_class_name, d.confidence) for d in fusion.detect(None))
    assert kept == [("alligator_crack", 0.45), ("longitudinal_crack", 0.25)]
    tracked = sorted((t.detection.raw_class_name, t.track_id) for t in fusion.track(None))
    assert tracked == [("alligator_crack", 2), ("longitudinal_crack", 3)]
