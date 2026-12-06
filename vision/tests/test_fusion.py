"""Class-wise fusion detector behaviour with fake member detectors."""

from typing import Any

import pytest

from roadguard_vision.config import ModelClassesConfig
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.fusion import (
    TRACK_ID_STRIDE,
    FusionConfig,
    FusionDetector,
    FusionMember,
)
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection


def _det(cid: int, name: str, conf: float) -> Detection:
    dtype = DamageType.POTHOLE if name == "pothole" else DamageType.CRACK
    return Detection(cid, name, dtype, conf, BoundingBox(x=1, y=1, width=5, height=5))


class _Fake(BaseDetector):
    def __init__(self, names: dict[int, str], dets: list[Detection]) -> None:
        self._names, self._dets, self._loaded = names, dets, False
        self.threshold: float | None = None
        self.reset_calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def model_names(self) -> dict[int, str]:
        return self._names

    def load(self) -> None:
        self._loaded = True

    def set_confidence_threshold(self, value: float) -> None:
        self.threshold = value

    def detect(self, image: Any) -> list[Detection]:
        return list(self._dets)

    def track(self, image: Any) -> list[TrackedDetection]:
        return [TrackedDetection(track_id=7, detection=d) for d in self._dets]

    def reset_tracker(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self._loaded = False


FOUR = {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"}


def _fusion() -> tuple[FusionDetector, _Fake, _Fake]:
    cracks = _Fake(FOUR, [_det(0, "longitudinal_crack", 0.6), _det(3, "pothole", 0.9)])
    potholes = _Fake({0: "pothole"}, [_det(0, "pothole", 0.25), _det(0, "pothole", 0.1)])
    fusion = FusionDetector(
        [
            FusionMember(
                "cracks",
                cracks,
                frozenset({"longitudinal_crack", "transverse_crack", "alligator_crack"}),
            ),
            FusionMember("potholes", potholes, frozenset({"pothole"}), min_confidence=0.2),
        ]
    )
    return fusion, cracks, potholes


def test_fusion_keeps_assigned_classes_and_member_thresholds() -> None:
    fusion, cracks, potholes = _fusion()
    fusion.load()
    fusion.set_confidence_threshold(0.35)
    assert cracks.threshold == 0.35 and potholes.threshold == 0.2

    dets = fusion.detect(None)
    names = sorted(d.raw_class_name for d in dets)
    # Crack model's pothole (wrong class for it) is dropped; specialist's 0.10 is below 0.20.
    assert names == ["longitudinal_crack", "pothole"]
    ids = {d.raw_class_name: d.class_id for d in dets}
    assert ids["pothole"] != ids["longitudinal_crack"]
    assert set(fusion.model_names.values()) == {
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    }


def test_fusion_namespaces_track_ids_and_resets_all_members() -> None:
    fusion, cracks, potholes = _fusion()
    fusion.load()
    tracked = fusion.track(None)
    assert sorted(t.track_id for t in tracked) == [7, TRACK_ID_STRIDE + 7]
    fusion.reset_tracker()
    assert cracks.reset_calls == potholes.reset_calls == 1


def test_fusion_rejects_missing_or_overlapping_classes() -> None:
    lonely = FusionDetector([FusionMember("p", _Fake({0: "pothole"}, []), frozenset({"rutting"}))])
    with pytest.raises(ValueError, match="does not provide"):
        lonely.load()
    with pytest.raises(ValueError, match="more than one member"):
        FusionConfig.model_validate(
            {
                "members": [
                    {
                        "name": "a",
                        "weights": "a.pt",
                        "classes_config": "a.yaml",
                        "use_classes": ["pothole"],
                    },
                    {
                        "name": "b",
                        "weights": "b.pt",
                        "classes_config": "b.yaml",
                        "use_classes": ["pothole"],
                    },
                ]
            }
        )


def test_specialist_class_subset_config_requires_explicit_flag() -> None:
    mapping = {"pothole": {"damage_type": "POTHOLE", "rdd_code": "D40"}}
    with pytest.raises(ValueError, match="missing"):
        ModelClassesConfig.model_validate(
            {"model_id": "x", "expected_classes": ["pothole"], "mapping": mapping}
        )
    cfg = ModelClassesConfig.model_validate(
        {"model_id": "x", "expected_classes": ["pothole"], "mapping": mapping, "class_subset": True}
    )
    assert cfg.class_subset is True


def test_fusion_member_imgsz_overrides_pipeline_resolution() -> None:
    from pathlib import Path

    from roadguard_vision.config import PipelineConfig

    repo = Path(__file__).resolve().parents[2]
    config = FusionConfig.model_validate(
        {
            "members": [
                {
                    "name": "cracks",
                    "weights": "models/weights/rdd2022-yolov8s.pt",
                    "classes_config": "vision/configs/model_classes.yaml",
                    "use_classes": ["longitudinal_crack"],
                },
                {
                    "name": "pothole",
                    "weights": "models/weights/pothole-specialist-p1.pt",
                    "classes_config": "vision/configs/model_classes_p1.yaml",
                    "use_classes": ["pothole"],
                    "imgsz": 1024,
                },
            ]
        }
    )
    fusion = FusionDetector.from_config(
        config, base_dir=repo, pipeline_config=PipelineConfig(imgsz=640, device="cpu")
    )
    sizes = [m.detector._pipeline_config.imgsz for m in fusion.members]  # noqa: SLF001
    assert sizes == [640, 1024]
    assert fusion.members[1].detector._pipeline_config.device == "cpu"  # noqa: SLF001


def test_fusion_member_tta_only_for_flagged_member() -> None:
    from pathlib import Path

    from roadguard_vision.config import PipelineConfig

    repo = Path(__file__).resolve().parents[2]
    config = FusionConfig.model_validate(
        {
            "members": [
                {
                    "name": "cracks",
                    "weights": "models/weights/rdd2022-yolov8s.pt",
                    "classes_config": "vision/configs/model_classes.yaml",
                    "use_classes": ["longitudinal_crack"],
                },
                {
                    "name": "pothole",
                    "weights": "models/weights/pothole-specialist-p1.pt",
                    "classes_config": "vision/configs/model_classes_p1.yaml",
                    "use_classes": ["pothole"],
                    "tta": True,
                },
            ]
        }
    )
    fusion = FusionDetector.from_config(
        config, base_dir=repo, pipeline_config=PipelineConfig(device="cpu")
    )
    flags = [m.detector._pipeline_config.single_frame_tta for m in fusion.members]  # noqa: SLF001
    assert flags == [False, True]


def test_single_frame_tta_reaches_predict_but_not_track() -> None:
    from pathlib import Path

    import numpy as np

    from roadguard_vision.config import PipelineConfig, load_model_classes_config
    from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector

    repo = Path(__file__).resolve().parents[2]
    detector = YoloRoadDamageDetector(
        repo / "models/weights/pothole-specialist-p1.pt",
        load_model_classes_config(repo / "vision/configs/model_classes_p1.yaml"),
        PipelineConfig(device="cpu", single_frame_tta=True),
    )
    calls: dict[str, dict] = {}

    class _Model:
        def predict(self, **kw):  # noqa: ANN003, ANN202
            calls["predict"] = kw
            return []

        def track(self, **kw):  # noqa: ANN003, ANN202
            calls["track"] = kw
            return []

    detector._ensure_loaded = lambda: _Model()  # type: ignore[method-assign]  # noqa: SLF001
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    detector.detect(frame)
    detector.track(frame)
    assert calls["predict"]["augment"] is True
    assert "augment" not in calls["track"]


def _box_det(conf: float, x: float) -> Detection:
    return Detection(
        0, "pothole", DamageType.POTHOLE, conf, BoundingBox(x=x, y=0, width=10, height=10)
    )


def test_single_frame_member_ensembles_on_detect_only() -> None:
    near = _Fake({0: "pothole"}, [_box_det(0.4, 0), _box_det(0.3, 50)])
    far = _Fake({0: "pothole"}, [_box_det(0.2, 1), _box_det(0.25, 100)])
    fusion = FusionDetector(
        [
            FusionMember("far", far, frozenset({"pothole"}), min_confidence=0.15),
            FusionMember(
                "near", near, frozenset({"pothole"}), min_confidence=0.35, single_frame_only=True
            ),
        ]
    )
    fusion.load()
    dets = fusion.detect(None)
    # near@x=0 (0.4) beats overlapping far@x=1 (0.2); near@x=50 (0.3) is below 0.35.
    assert sorted((d.bbox.x, d.confidence) for d in dets) == [(0, 0.4), (100, 0.25)]
    assert len({d.class_id for d in dets}) == 1
    # Tracking ignores the single-frame member entirely.
    assert sorted(t.detection.bbox.x for t in fusion.track(None)) == [1, 100]


def test_config_allows_shared_class_only_with_single_frame_member() -> None:
    def member(name: str, **extra: object) -> dict[str, object]:
        return {
            "name": name,
            "weights": f"{name}.pt",
            "classes_config": f"{name}.yaml",
            "use_classes": ["pothole"],
            **extra,
        }

    FusionConfig.model_validate({"members": [member("a"), member("b", single_frame_only=True)]})
    with pytest.raises(ValueError, match="more than one member"):
        FusionConfig.model_validate(
            {
                "members": [
                    member("a"),
                    member("b", single_frame_only=True),
                    member("c", single_frame_only=True),
                ]
            }
        )
