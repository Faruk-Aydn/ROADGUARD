"""Ultralytics YOLO road damage detector with SHA256, class verification, and ByteTrack."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from roadguard_vision.config import (
    ModelClassesConfig,
    PipelineConfig,
    compute_file_sha256,
    resolve_device,
    validate_model_names,
)
from roadguard_vision.detectors.base import BaseDetector
from roadguard_vision.errors import ModelHashMismatchError, ModelUnavailableError
from roadguard_vision.types import BoundingBox, Detection, TrackedDetection

DEFAULT_TRACKER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "bytetrack.yaml"


def _default_yolo_factory(weights_path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights_path)


class YoloRoadDamageDetector(BaseDetector):
    """Real YOLOv8 inference and ByteTrack tracker with strict model integrity checks."""

    def __init__(
        self,
        weights_path: Path | str,
        classes_config: ModelClassesConfig,
        pipeline_config: PipelineConfig | None = None,
        *,
        tracker_config_path: Path | str | None = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._weights_path = Path(weights_path)
        self._classes_config = classes_config
        self._pipeline_config = pipeline_config or PipelineConfig()
        self._tracker_config_path = Path(tracker_config_path or DEFAULT_TRACKER_CONFIG)
        self._model_factory = model_factory or _default_yolo_factory
        self._confidence_threshold: float = self._pipeline_config.confidence_threshold

        self._model: Any = None
        self._device: str = "cpu"
        self._model_names: dict[int, str] = {}

    def set_confidence_threshold(self, confidence_threshold: float) -> None:
        """Update per-run inference confidence threshold without reloading weights."""
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be between 0.0 (exclusive) and 1.0.")
        self._confidence_threshold = float(confidence_threshold)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_names(self) -> dict[int, str]:
        return dict(self._model_names)

    def load(self) -> None:
        if not self._weights_path.is_file():
            raise ModelUnavailableError(f"Model ağırlık dosyası bulunamadı: {self._weights_path}")

        expected_sha = self._classes_config.weights_sha256
        if expected_sha:
            actual_sha = compute_file_sha256(self._weights_path)
            if actual_sha.lower() != expected_sha.strip().lower():
                raise ModelHashMismatchError(
                    "Model ağırlık dosyasının SHA256 özeti beklenen değerle uyuşmuyor."
                )

        if not self._tracker_config_path.is_file():
            raise ModelUnavailableError(
                f"ByteTrack yapılandırma dosyası bulunamadı: {self._tracker_config_path}"
            )

        resolved_device = resolve_device(self._pipeline_config.device)
        candidate_model = self._model_factory(str(self._weights_path))
        raw_names = getattr(candidate_model, "names", None)
        if not isinstance(raw_names, dict) or not raw_names:
            raise ModelUnavailableError(
                "Yüklenen model ağırlığından sınıf isimleri (model.names) okunamadı."
            )

        verified_names = validate_model_names(self._classes_config, raw_names)
        self._model = candidate_model
        self._device = resolved_device
        self._model_names = verified_names

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            raise ModelUnavailableError("Model yüklenmeden çıkarım yapılamaz. Önce load() çağırın.")
        return self._model

    def _parse_detections(
        self,
        result: Any,
        *,
        require_track_id: bool,
        y_offset: int = 0,
    ) -> list[Detection] | list[TrackedDetection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.tolist()
        conf_list = boxes.conf.tolist()
        cls_list = boxes.cls.tolist()
        raw_ids = getattr(boxes, "id", None)
        id_list: list[Any] | None = raw_ids.tolist() if raw_ids is not None else None

        if require_track_id and id_list is None:
            # ByteTrack has not confirmed any persistent track ID on this frame yet.
            return []

        parsed_detections: list[Detection] = []
        parsed_tracked: list[TrackedDetection] = []

        for idx, (coords, conf, cls_val) in enumerate(
            zip(xyxy_list, conf_list, cls_list, strict=True)
        ):
            class_id = int(cls_val)
            raw_class_name = self._model_names[class_id]
            damage_type = self._classes_config.mapping[raw_class_name].damage_type
            x1, y1, x2, y2 = coords
            # ROI inference returns band coordinates; shift them back into the full frame.
            y1 += y_offset
            y2 += y_offset
            bbox = BoundingBox(
                x=int(round(x1)),
                y=int(round(y1)),
                width=max(1, int(round(x2 - x1))),
                height=max(1, int(round(y2 - y1))),
            )
            detection = Detection(
                class_id=class_id,
                raw_class_name=raw_class_name,
                damage_type=damage_type,
                confidence=float(conf),
                bbox=bbox,
            )

            if require_track_id:
                raw_track_id = id_list[idx] if id_list is not None else None
                if raw_track_id is None:
                    # Skip unconfirmed or temporarily lost track IDs without fabricating one.
                    continue
                parsed_tracked.append(
                    TrackedDetection(track_id=int(raw_track_id), detection=detection)
                )
            else:
                parsed_detections.append(detection)

        return parsed_tracked if require_track_id else parsed_detections

    def detect(self, image: Any) -> list[Detection]:
        model = self._ensure_loaded()
        results = model.predict(
            source=image,
            conf=self._confidence_threshold,
            iou=self._pipeline_config.iou_threshold,
            imgsz=self._pipeline_config.imgsz,
            augment=self._pipeline_config.single_frame_tta,
            device=self._device,
            batch=1,
            verbose=False,
        )
        if not results:
            return []
        return self._parse_detections(results[0], require_track_id=False)  # type: ignore[return-value]

    def _roi_input(self, image: Any) -> tuple[Any, int, int]:
        """Return (inference image, y offset, imgsz) for tracking; full frame when ROI is off.

        Row slicing keeps a C-contiguous view (no copy). ByteTrack then runs in band
        coordinates, which is a pure translation of the full frame, so IoU matching and the
        Kalman motion model behave the same; boxes are shifted back in `_parse_detections`.
        """
        roi = self._pipeline_config.roi
        imgsz = self._pipeline_config.imgsz
        if roi is None or getattr(image, "ndim", 0) < 2:
            return image, 0, imgsz
        y0, y1 = roi.rows(int(image.shape[0]))
        return image[y0:y1], y0, roi.imgsz or imgsz

    def track(self, image: Any) -> list[TrackedDetection]:
        model = self._ensure_loaded()
        source, y_offset, imgsz = self._roi_input(image)
        results = model.track(
            source=source,
            conf=self._confidence_threshold,
            iou=self._pipeline_config.iou_threshold,
            imgsz=imgsz,
            device=self._device,
            persist=True,
            tracker=str(self._tracker_config_path),
            verbose=False,
        )
        if not results:
            return []
        return self._parse_detections(  # type: ignore[return-value]
            results[0], require_track_id=True, y_offset=y_offset
        )

    def reset_tracker(self) -> None:
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()

    def close(self) -> None:
        was_cuda = self._device.startswith("cuda")
        self._model = None
        self._model_names = {}
        self._device = "cpu"
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
