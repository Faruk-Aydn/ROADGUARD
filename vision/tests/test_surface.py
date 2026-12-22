"""Road-surface gate: crop, smoothing, filtering and its use in the fusion detector."""

from typing import Any

import numpy as np
import pytest

from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.fusion import FusionConfig, FusionDetector, FusionMember
from roadguard_vision.surface import (
    SurfaceBand,
    SurfaceGate,
    SurfaceGateConfig,
    crop_surface_band,
)
from roadguard_vision.types import BoundingBox, DamageType, Detection, TrackedDetection

CRACKS = ["longitudinal_crack", "transverse_crack", "alligator_crack"]
FOUR = {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"}


def _det(cid: int, name: str, conf: float) -> Detection:
    dtype = DamageType.POTHOLE if name == "pothole" else DamageType.CRACK
    return Detection(cid, name, dtype, conf, BoundingBox(x=1, y=1, width=5, height=5))


class _Fake(BaseDetector):
    """Member detector returning fixed detections (own copy: test packages share a name)."""

    def __init__(self, names: dict[int, str], dets: list[Detection]) -> None:
        self._names, self._dets, self._loaded = names, dets, False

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
        pass

    def detect(self, image: Any) -> list[Detection]:
        return list(self._dets)

    def track(self, image: Any) -> list[TrackedDetection]:
        return [TrackedDetection(track_id=7, detection=d) for d in self._dets]

    def reset_tracker(self) -> None:
        pass

    def close(self) -> None:
        self._loaded = False


class _Classifier:
    """Returns a scripted paving probability per call and records the crops it saw."""

    def __init__(self, paving: list[float]) -> None:
        self._paving = list(paving)
        self.crops: list[np.ndarray] = []
        self.loaded_on: str | None = None

    @property
    def class_names(self) -> list[str]:
        return ["asphalt", "paving", "unpaved"]

    @property
    def is_loaded(self) -> bool:
        return self.loaded_on is not None

    def load(self, device: str | None = None) -> None:
        self.loaded_on = device

    def __call__(self, crop: np.ndarray) -> dict[str, float]:
        self.crops.append(crop)
        p = self._paving.pop(0) if self._paving else 0.0
        return {"asphalt": 1.0 - p, "paving": p, "unpaved": 0.0}


def _gate(paving: list[float], **overrides: Any) -> tuple[SurfaceGate, _Classifier]:
    cfg = SurfaceGateConfig(
        weights="unused.pt",
        suppress_classes=CRACKS,
        **{"every_n_frames": 1, "window": 1, **overrides},
    )
    clf = _Classifier(paving)
    return SurfaceGate(cfg, clf), clf


def test_crop_surface_band_takes_the_configured_region() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[288:634, 320:960] = 200  # exactly the default band (0.40-0.88 x 0.25-0.75)
    crop = crop_surface_band(image, SurfaceBand(), size=64)
    assert crop.shape == (64, 64, 3)
    assert crop.min() == 200


def test_surface_band_rejects_degenerate_band() -> None:
    with pytest.raises(ValueError):
        SurfaceBand(top=0.5, bottom=0.52)


def test_gate_classifies_every_n_frames_and_averages_the_window() -> None:
    gate, clf = _gate([0.9, 0.2, 0.1], every_n_frames=3, window=2, min_probability=0.6)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert gate.gated_probability is None and not gate.active
    gate.observe(frame)  # frame 0: classified (0.9)
    assert gate.active
    gate.observe(frame)
    gate.observe(frame)
    assert len(clf.crops) == 1
    gate.observe(frame)  # frame 3: classified (0.2) -> mean 0.55 < 0.6
    assert len(clf.crops) == 2
    assert gate.gated_probability == pytest.approx(0.55)
    assert not gate.active


def test_gate_filters_only_suppressed_classes_while_active() -> None:
    gate, _ = _gate([0.95, 0.05])
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    names = ["alligator_crack", "pothole", "longitudinal_crack"]
    gate.observe(frame)
    assert gate.filter(names, lambda n: n) == ["pothole"]
    gate.observe(frame)
    assert gate.filter(names, lambda n: n) == names


def test_gate_reset_forgets_history() -> None:
    gate, _ = _gate([0.95])
    gate.observe(np.zeros((360, 640, 3), dtype=np.uint8))
    assert gate.active
    gate.reset()
    assert gate.gated_probability is None and not gate.active


def _fusion_with_gate(paving: list[float]) -> tuple[FusionDetector, _Classifier]:
    cracks = _Fake(FOUR, [_det(2, "alligator_crack", 0.7), _det(0, "longitudinal_crack", 0.6)])
    potholes = _Fake({0: "pothole"}, [_det(0, "pothole", 0.5)])
    gate, clf = _gate(paving)
    fusion = FusionDetector(
        [
            FusionMember("cracks", cracks, frozenset(CRACKS)),
            FusionMember("potholes", potholes, frozenset({"pothole"}), min_confidence=0.2),
        ],
        surface_gate=gate,
    )
    fusion.set_confidence_threshold(0.2)
    return fusion, clf


def test_fusion_track_drops_cracks_on_paving_but_keeps_potholes() -> None:
    fusion, clf = _fusion_with_gate([0.9, 0.1])
    fusion.load()
    assert clf.loaded_on == "cpu"
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    on_paving = fusion.track(frame)
    assert [t.detection.raw_class_name for t in on_paving] == ["pothole"]
    on_asphalt = fusion.track(frame)
    assert sorted(t.detection.raw_class_name for t in on_asphalt) == [
        "alligator_crack",
        "longitudinal_crack",
        "pothole",
    ]


def test_fusion_detect_is_never_gated() -> None:
    fusion, clf = _fusion_with_gate([0.99])
    fusion.load()
    names = {d.raw_class_name for d in fusion.detect(np.zeros((720, 1280, 3), dtype=np.uint8))}
    assert "alligator_crack" in names
    assert clf.crops == []


def test_fusion_reset_tracker_resets_gate() -> None:
    fusion, _ = _fusion_with_gate([0.9])
    fusion.load()
    fusion.track(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert fusion.surface_gate is not None and fusion.surface_gate.active
    fusion.reset_tracker()
    assert not fusion.surface_gate.active


def test_fusion_load_rejects_unknown_gated_surface() -> None:
    cracks = _Fake(FOUR, [])
    gate = SurfaceGate(
        SurfaceGateConfig(weights="x.pt", suppress_classes=CRACKS, gated_surfaces=["gravel"]),
        _Classifier([]),
    )
    fusion = FusionDetector([FusionMember("cracks", cracks, frozenset(CRACKS))], surface_gate=gate)
    with pytest.raises(ValueError, match="gravel"):
        fusion.load()


def test_fusion_config_rejects_gating_untracked_class() -> None:
    raw = {
        "members": [
            {
                "name": "cracks",
                "weights": "a.pt",
                "classes_config": "c.yaml",
                "use_classes": CRACKS,
            }
        ],
        "surface_gate": {"weights": "s.pt", "suppress_classes": ["pothole"]},
    }
    with pytest.raises(ValueError, match="pothole"):
        FusionConfig.model_validate(raw)


def test_yolo_surface_classifier_checks_file_and_sha(tmp_path) -> None:  # noqa: ANN001
    from roadguard_vision.errors import ModelHashMismatchError, ModelUnavailableError
    from roadguard_vision.surface import YoloSurfaceClassifier

    with pytest.raises(ModelUnavailableError):
        YoloSurfaceClassifier(tmp_path / "missing.pt", input_size=64).load()
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"not a model")
    with pytest.raises(ModelHashMismatchError):
        YoloSurfaceClassifier(weights, input_size=64, weights_sha256="0" * 64).load()


def test_surface_gate_config_rejects_malformed_sha() -> None:
    with pytest.raises(ValueError):
        SurfaceGateConfig(weights="w.pt", suppress_classes=CRACKS, weights_sha256="abc")
