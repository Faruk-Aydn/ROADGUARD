"""Configuration schemas, device resolution, and model class validation."""

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from roadguard_vision.errors import DeviceUnavailableError
from roadguard_vision.types import DamageType

REQUIRED_RDD_CODES = frozenset({"D00", "D10", "D20", "D40"})


class ModelClassMismatchError(ValueError):
    """Raised when loaded model weights do not match expected RDD2022 classes or mapping."""

    def __init__(
        self,
        message: str,
        *,
        expected: dict[int, str] | None = None,
        actual: dict[int, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.expected = expected or {}
        self.actual = actual or {}


class ClassMappingEntry(BaseModel):
    """Maps a raw model class name to canonical damage type and RDD2022 code."""

    damage_type: DamageType
    rdd_code: Literal["D00", "D10", "D20", "D40"]


class ModelClassesConfig(BaseModel):
    """Expected model metadata, class ordering, and RDD2022 damage mapping."""

    model_id: str
    weights_sha256: str | None = None
    expected_classes: list[str] = Field(min_length=1)
    mapping: dict[str, ClassMappingEntry]
    # A specialist model (e.g. pothole-only) may cover a subset of RDD codes when it is
    # combined with other models through a fusion configuration.
    class_subset: bool = False

    @model_validator(mode="after")
    def validate_mapping_completeness(self) -> "ModelClassesConfig":
        if len(set(self.expected_classes)) != len(self.expected_classes):
            raise ValueError("expected_classes contains duplicate class names.")

        missing = [name for name in self.expected_classes if name not in self.mapping]
        if missing:
            raise ValueError(f"Missing mapping entries for expected classes: {missing}")

        rdd_codes = [self.mapping[name].rdd_code for name in self.expected_classes]
        if len(set(rdd_codes)) != len(rdd_codes):
            raise ValueError("Duplicate RDD codes found in mapping for expected_classes.")
        if self.class_subset:
            if not set(rdd_codes) <= REQUIRED_RDD_CODES:
                raise ValueError("Specialist mapping uses unknown RDD2022 codes.")
        elif set(rdd_codes) != REQUIRED_RDD_CODES:
            missing_codes = sorted(REQUIRED_RDD_CODES - set(rdd_codes))
            raise ValueError(f"Mapping must cover all RDD2022 codes; missing: {missing_codes}")

        return self


class RoiConfig(BaseModel):
    """Horizontal road band used for tracking inference (vehicle-mounted camera).

    `top`/`bottom` are fractions of the frame height. The band is cropped at full frame width
    (sky above and the bonnet below are dropped), inferred with a rectangular letterbox at
    `imgsz` (defaults to the detector's imgsz) and the boxes are shifted back to full-frame
    coordinates. Cropping a 1280x720 frame to a ~0.3-high band and inferring at imgsz=1280
    keeps objects at their native size (scale 1.0 instead of 0.5) at a similar pixel cost.
    """

    top: float = Field(ge=0.0, lt=1.0)
    bottom: float = Field(gt=0.0, le=1.0)
    imgsz: int | None = Field(default=None, ge=160)

    @model_validator(mode="after")
    def validate_band(self) -> "RoiConfig":
        if self.bottom - self.top < 0.05:
            raise ValueError("ROI bottom must be at least 0.05 below top.")
        return self

    def rows(self, frame_height: int) -> tuple[int, int]:
        """Pixel rows [y0, y1) of the band in a frame of `frame_height` pixels."""
        y0 = min(max(int(round(self.top * frame_height)), 0), frame_height - 1)
        y1 = min(max(int(round(self.bottom * frame_height)), y0 + 1), frame_height)
        return y0, y1


class PipelineConfig(BaseModel):
    """Runtime parameters for the vision detection and tracking pipeline."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    min_track_frames: int = Field(default=3, ge=1, le=30)
    target_width: int = Field(default=1280, ge=320)
    target_height: int = Field(default=720, ge=240)
    imgsz: int = Field(default=640, ge=160)
    # Test-time augmentation for single-frame (image) analysis only; tracking paths
    # (live camera, video) never use it because it costs ~2.4x inference time.
    single_frame_tta: bool = False
    # Road-band crop for tracking paths (live camera, video). None = full frame (default).
    # Single images always use the full frame: their framing (e.g. close-ups) is unknown.
    roi: RoiConfig | None = None


def resolve_device(requested: str = "auto", *, cuda_available: bool | None = None) -> str:
    """Resolve compute device string (`cuda:0` or `cpu`) with controlled fallback."""
    mode = requested.strip().lower()
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device option '{requested}'. Use 'auto', 'cuda', or 'cpu'.")

    if mode == "cpu":
        return "cpu"

    if cuda_available is None:
        try:
            import torch

            has_cuda = bool(torch.cuda.is_available())
        except ImportError:
            has_cuda = False
    else:
        has_cuda = cuda_available

    if mode == "cuda":
        if not has_cuda:
            raise DeviceUnavailableError(
                "CUDA cihazı istendi ancak bu ortamda kullanılabilir NVIDIA CUDA aygıtı bulunamadı."
            )
        return "cuda:0"

    return "cuda:0" if has_cuda else "cpu"


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_classes_config(path: Path) -> ModelClassesConfig:
    """Load and validate model class mapping configuration from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid model classes config structure in {path}")
    return ModelClassesConfig.model_validate(raw)


def validate_model_names(
    config: ModelClassesConfig, actual_names: dict[int, str]
) -> dict[int, str]:
    """Verify loaded model class indices and names exactly match expected_classes.

    Raises ModelClassMismatchError on count, index, or name mismatches.
    """
    expected = {idx: name for idx, name in enumerate(config.expected_classes)}
    normalized_actual = {int(idx): str(name) for idx, name in actual_names.items()}

    if normalized_actual != expected:
        raise ModelClassMismatchError(
            "Model class indices or names do not match expected RDD2022 configuration.",
            expected=expected,
            actual=normalized_actual,
        )

    return normalized_actual
