"""Class-wise fusion of several detectors (e.g. crack model + pothole specialist).

Each member contributes only the classes it is trusted for, with an optional per-member
minimum confidence. Members run on the same frame; track IDs are namespaced per member so
the deduplicator never merges tracks from different models.

A `single_frame_only` member runs on single images (uploads) only, never in tracking
(live camera / video). It may share a class with one tracking member; on single images the
same-class boxes of both are merged by greedy NMS (higher confidence wins).

Members run concurrently on a frame (one thread per member, each model used by one thread
at a time). Per-frame work is largely CPU-bound pre/post-processing and tracking, so this
gives ~1.4x FPS with two members on a laptop RTX 3050 (live in-vehicle use).

Optional per-member tracking options (all off by default; fusion_v2 uses them, fusion_v1 not):
`roi` (infer a horizontal road band only, boxes mapped back to the full frame), `tracker`
(member-specific ByteTrack yaml) and `class_min_confidence` (stricter per-class bars).

Optional fusion-level `surface_gate` (tracking only): a road-surface classifier drops the
configured crack classes while the vehicle is on paving stones (see roadguard_vision.surface).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from roadguard_vision.config import PipelineConfig, RoiConfig, load_model_classes_config
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.detectors.yolo_detector import YoloRoadDamageDetector
from roadguard_vision.surface import SurfaceGate, SurfaceGateConfig, YoloSurfaceClassifier
from roadguard_vision.types import Detection, TrackedDetection

TRACK_ID_STRIDE = 1_000_000


class FusionMemberConfig(BaseModel):
    name: str = Field(min_length=1)
    weights: str
    classes_config: str
    use_classes: list[str] = Field(min_length=1)
    min_confidence: float | None = Field(default=None, gt=0.0, le=1.0)
    # Inference size for this member; models trained at a higher resolution need it.
    imgsz: int | None = Field(default=None, ge=160)
    # Test-time augmentation on single images (uploads); ignored by tracking paths.
    tta: bool = False
    # Run only in detect() (single images); skipped by track(). May share classes.
    single_frame_only: bool = False
    # Road-band crop for tracking (live camera / video); None = full frame. See RoiConfig.
    roi: RoiConfig | None = None
    # Per-member ByteTrack config (repo-relative path); None = vision/configs/bytetrack.yaml.
    tracker: str | None = None
    # Stricter per-class bars on top of the member threshold (single images and tracking). In
    # tracking they act after ByteTrack: the tracker still sees detections down to the member
    # threshold, so tracks stay continuous; only the hits that count towards an event change.
    class_min_confidence: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_member_options(self) -> FusionMemberConfig:
        unknown = set(self.class_min_confidence) - set(self.use_classes)
        if unknown:
            raise ValueError(f"class_min_confidence for classes not in use: {sorted(unknown)}")
        for name, value in self.class_min_confidence.items():
            if not 0.0 < value <= 1.0:
                raise ValueError(f"class_min_confidence[{name}] must be in (0, 1].")
        if self.single_frame_only and (self.roi is not None or self.tracker is not None):
            raise ValueError("roi/tracker apply to tracking; single_frame_only never tracks.")
        return self


class FusionConfig(BaseModel):
    members: list[FusionMemberConfig] = Field(min_length=1)
    surface_gate: SurfaceGateConfig | None = None

    @model_validator(mode="after")
    def validate_disjoint(self) -> FusionConfig:
        # Tracking stays one-model-per-class; single-image paths may ensemble.
        for frame_only in (False, True):
            seen: set[str] = set()
            for member in self.members:
                if member.single_frame_only != frame_only:
                    continue
                overlap = seen & set(member.use_classes)
                if overlap:
                    raise ValueError(f"Classes assigned to more than one member: {sorted(overlap)}")
                seen |= set(member.use_classes)
        if self.surface_gate is not None:
            tracked = {c for m in self.members if not m.single_frame_only for c in m.use_classes}
            unknown = set(self.surface_gate.suppress_classes) - tracked
            if unknown:
                raise ValueError(
                    f"surface_gate.suppress_classes not tracked by any member: {sorted(unknown)}"
                )
        return self


def load_fusion_config(path: Path | str) -> FusionConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid fusion config structure in {path}")
    return FusionConfig.model_validate(raw)


@dataclass
class FusionMember:
    name: str
    detector: BaseDetector
    use_classes: frozenset[str]
    min_confidence: float | None = None
    single_frame_only: bool = False
    class_min_confidence: dict[str, float] = field(default_factory=dict)


MERGE_IOU = 0.5


def _iou(a: Detection, b: Detection) -> float:
    ax2, ay2 = a.bbox.x + a.bbox.width, a.bbox.y + a.bbox.height
    bx2, by2 = b.bbox.x + b.bbox.width, b.bbox.y + b.bbox.height
    iw = max(0.0, min(ax2, bx2) - max(a.bbox.x, b.bbox.x))
    ih = max(0.0, min(ay2, by2) - max(a.bbox.y, b.bbox.y))
    inter = iw * ih
    union = a.bbox.width * a.bbox.height + b.bbox.width * b.bbox.height - inter
    return inter / union if union > 0 else 0.0


def merge_same_class(dets: list[Detection], iou_threshold: float = MERGE_IOU) -> list[Detection]:
    """Greedy per-class NMS across members: the higher-confidence box of an overlap wins."""
    kept: list[Detection] = []
    for det in sorted(dets, key=lambda d: -d.confidence):
        if all(
            k.raw_class_name != det.raw_class_name or _iou(k, det) < iou_threshold for k in kept
        ):
            kept.append(det)
    return kept


class FusionDetector(BaseDetector):
    """Runs member detectors and keeps each member's assigned classes only."""

    def __init__(
        self, members: list[FusionMember], *, surface_gate: SurfaceGate | None = None
    ) -> None:
        if not members:
            raise ValueError("FusionDetector requires at least one member.")
        self._members = members
        self._surface_gate = surface_gate
        self._session_threshold = 0.35
        # One collision-free class index space across members, in config order.
        ordered = list(dict.fromkeys(name for m in members for name in sorted(m.use_classes)))
        self._canonical_ids = {name: idx for idx, name in enumerate(ordered)}
        self._pool: ThreadPoolExecutor | None = None
        self._shared = len(ordered) < sum(len(m.use_classes) for m in members)

    @classmethod
    def from_config(
        cls,
        config: FusionConfig,
        *,
        base_dir: Path,
        pipeline_config: PipelineConfig | None = None,
    ) -> FusionDetector:
        def _resolve(raw: str) -> Path:
            path = Path(raw)
            return path if path.is_absolute() else (base_dir / path).resolve()

        base_pipeline = pipeline_config or PipelineConfig()

        def _pipeline_for(m: FusionMemberConfig) -> PipelineConfig:
            update: dict[str, object] = {}
            if m.imgsz is not None:
                update["imgsz"] = m.imgsz
            if m.tta:
                update["single_frame_tta"] = True
            if m.roi is not None:
                update["roi"] = m.roi
            return base_pipeline.model_copy(update=update) if update else base_pipeline

        members = [
            FusionMember(
                name=m.name,
                detector=YoloRoadDamageDetector(
                    _resolve(m.weights),
                    load_model_classes_config(_resolve(m.classes_config)),
                    _pipeline_for(m),
                    tracker_config_path=_resolve(m.tracker) if m.tracker else None,
                ),
                use_classes=frozenset(m.use_classes),
                min_confidence=m.min_confidence,
                single_frame_only=m.single_frame_only,
                class_min_confidence=dict(m.class_min_confidence),
            )
            for m in config.members
        ]
        gate = None
        if config.surface_gate is not None:
            gate_cfg = config.surface_gate
            classifier = YoloSurfaceClassifier(
                _resolve(gate_cfg.weights),
                input_size=gate_cfg.input_size,
                weights_sha256=gate_cfg.weights_sha256,
            )
            gate = SurfaceGate(gate_cfg, classifier)
        return cls(members, surface_gate=gate)

    @property
    def members(self) -> list[FusionMember]:
        return list(self._members)

    @property
    def surface_gate(self) -> SurfaceGate | None:
        return self._surface_gate

    def set_confidence_threshold(self, confidence_threshold: float) -> None:
        """Session threshold; a member's own min_confidence takes precedence when set."""
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be between 0.0 (exclusive) and 1.0.")
        self._session_threshold = float(confidence_threshold)
        for member in self._members:
            setter = getattr(member.detector, "set_confidence_threshold", None)
            if callable(setter):
                setter(self._threshold_for(member))

    def _threshold_for(self, member: FusionMember) -> float:
        return (
            member.min_confidence if member.min_confidence is not None else self._session_threshold
        )

    def _keep(self, member: FusionMember, det: Detection) -> bool:
        if det.raw_class_name not in member.use_classes:
            return False
        bar = self._threshold_for(member)
        class_bar = member.class_min_confidence.get(det.raw_class_name)
        if class_bar is not None:
            bar = max(bar, class_bar)
        return det.confidence >= bar

    @property
    def is_loaded(self) -> bool:
        gate_loaded = self._surface_gate is None or bool(
            getattr(self._surface_gate.classifier, "is_loaded", True)
        )
        return gate_loaded and all(m.detector.is_loaded for m in self._members)

    @property
    def device(self) -> str:
        return self._members[0].detector.device

    @property
    def model_names(self) -> dict[int, str]:
        return {idx: name for name, idx in self._canonical_ids.items()}

    def _canonical(self, det: Detection) -> Detection:
        return replace(det, class_id=self._canonical_ids[det.raw_class_name])

    def load(self) -> None:
        for member in self._members:
            if not member.detector.is_loaded:
                member.detector.load()
            missing = member.use_classes - set(member.detector.model_names.values())
            if missing:
                raise ValueError(
                    f"Fusion member '{member.name}' does not provide classes: {sorted(missing)}"
                )
        if self._surface_gate is not None:
            classifier = self._surface_gate.classifier
            loader = getattr(classifier, "load", None)
            if callable(loader):
                loader(device=self.device)
            names = getattr(classifier, "class_names", None)
            if names is not None:
                missing = set(self._surface_gate.config.gated_surfaces) - set(names)
                if missing:
                    raise ValueError(f"Surface classifier has no classes: {sorted(missing)}")

    def _run_members(
        self, members: list[FusionMember], call: Callable[[FusionMember], list[Any]]
    ) -> list[list[Any]]:
        """Run `call` for each member concurrently; results keep member order."""
        if len(members) < 2:
            return [call(m) for m in members]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=len(self._members), thread_name_prefix="roadguard-fusion"
            )
        return list(self._pool.map(call, members))

    def detect(self, image: Any) -> list[Detection]:
        results = self._run_members(self._members, lambda m: m.detector.detect(image))
        out: list[Detection] = []
        for member, dets in zip(self._members, results, strict=True):
            out.extend(self._canonical(d) for d in dets if self._keep(member, d))
        return merge_same_class(out) if self._shared else out

    def track(self, image: Any) -> list[TrackedDetection]:
        indexed = [(i, m) for i, m in enumerate(self._members) if not m.single_frame_only]
        results = self._run_members([m for _, m in indexed], lambda m: m.detector.track(image))
        out: list[TrackedDetection] = []
        for (idx, member), tracks in zip(indexed, results, strict=True):
            for tracked in tracks:
                if self._keep(member, tracked.detection):
                    out.append(
                        TrackedDetection(
                            track_id=idx * TRACK_ID_STRIDE + tracked.track_id,
                            detection=self._canonical(tracked.detection),
                        )
                    )
        if self._surface_gate is not None:
            self._surface_gate.observe(image)
            out = self._surface_gate.filter(out, lambda t: t.detection.raw_class_name)
        return out

    def reset_tracker(self) -> None:
        for member in self._members:
            member.detector.reset_tracker()
        if self._surface_gate is not None:
            self._surface_gate.reset()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for member in self._members:
            member.detector.close()
