"""Road-surface gate for vehicle-mounted tracking (live camera, recorded drives).

Why: the crack model is trained on asphalt/concrete (RDD2022). On interlocking paving stones and
setts the joint pattern looks like alligator cracking and produces confident false alarms
(field session 55: 7 of 8 events). A small image classifier looks at the road band in front of
the vehicle every few frames; while the smoothed probability of a gated surface (paving) is
high, the configured crack classes are dropped. Pothole classes are never gated.

The crop is shared by the dataset builder (scripts/training/build_surface_v1.py) and runtime,
so the classifier sees the same framing in training and in the car.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from roadguard_vision.config import compute_file_sha256
from roadguard_vision.errors import ModelHashMismatchError, ModelUnavailableError

# top, bottom, left, right as frame fractions. Tall on purpose: a phone holder shakes on paving
# and the road moves between y~0.45 and ~0.88 (session 55), the bonnet below it. The classifier
# is trained with synthetic bonnets so the occluded part does not decide the surface.
DEFAULT_BAND = (0.40, 0.88, 0.25, 0.75)
DEFAULT_INPUT_SIZE = 288


class SurfaceBand(BaseModel):
    """Road area in front of the vehicle, as fractions of the frame (16:9 phone mount)."""

    top: float = Field(default=DEFAULT_BAND[0], ge=0.0, lt=1.0)
    bottom: float = Field(default=DEFAULT_BAND[1], gt=0.0, le=1.0)
    left: float = Field(default=DEFAULT_BAND[2], ge=0.0, lt=1.0)
    right: float = Field(default=DEFAULT_BAND[3], gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_band(self) -> SurfaceBand:
        if self.bottom - self.top < 0.05 or self.right - self.left < 0.05:
            raise ValueError("Surface band must be at least 0.05 high and wide.")
        return self


def crop_surface_band(
    image: np.ndarray, band: SurfaceBand | None = None, size: int = DEFAULT_INPUT_SIZE
) -> np.ndarray:
    """Crop the road band and resize it to a `size` x `size` classifier input (same channels)."""
    band = band or SurfaceBand()
    if image.ndim < 2 or image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError(f"Expected an HxW[xC] image, got shape {image.shape}.")
    h, w = image.shape[:2]
    y0 = min(int(round(band.top * h)), h - 1)
    x0 = min(int(round(band.left * w)), w - 1)
    y1 = min(max(int(round(band.bottom * h)), y0 + 1), h)
    x1 = min(max(int(round(band.right * w)), x0 + 1), w)
    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class SurfaceGateConfig(BaseModel):
    """Fusion-level `surface_gate` block. Applies to tracking paths only, never single images."""

    weights: str
    # Pinned like the detector weights (model_classes*.yaml); None skips the check.
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    band: SurfaceBand = Field(default_factory=SurfaceBand)
    input_size: int = Field(default=DEFAULT_INPUT_SIZE, ge=32)
    gated_surfaces: list[str] = Field(default_factory=lambda: ["paving"], min_length=1)
    suppress_classes: list[str] = Field(min_length=1)
    # Classify every n-th tracked frame; the decision uses the mean of the last `window` results.
    every_n_frames: int = Field(default=5, ge=1)
    window: int = Field(default=3, ge=1)
    min_probability: float = Field(default=0.6, gt=0.0, le=1.0)


SurfaceClassifier = Callable[[np.ndarray], dict[str, float]]
T = TypeVar("T")


class SurfaceGate:
    """Smoothed surface decision over a stream of frames; filters gated classes when active."""

    def __init__(self, config: SurfaceGateConfig, classifier: SurfaceClassifier) -> None:
        self._config = config
        self._classifier = classifier
        self._suppress = frozenset(config.suppress_classes)
        self._gated = frozenset(config.gated_surfaces)
        self._recent: deque[float] = deque(maxlen=config.window)
        self._frames = 0
        self.last_probabilities: dict[str, float] = {}

    @property
    def config(self) -> SurfaceGateConfig:
        return self._config

    @property
    def classifier(self) -> SurfaceClassifier:
        return self._classifier

    @property
    def gated_probability(self) -> float | None:
        """Mean probability of the gated surfaces over the recent window (None before any)."""
        return sum(self._recent) / len(self._recent) if self._recent else None

    @property
    def active(self) -> bool:
        prob = self.gated_probability
        return prob is not None and prob >= self._config.min_probability

    def observe(self, image: np.ndarray) -> None:
        """Count a tracked frame and classify it when it is due (first frame, then every n)."""
        due = self._frames % self._config.every_n_frames == 0
        self._frames += 1
        if not due:
            return
        crop = crop_surface_band(image, self._config.band, self._config.input_size)
        probs = self._classifier(crop)
        self.last_probabilities = dict(probs)
        self._recent.append(sum(p for name, p in probs.items() if name in self._gated))

    def filter(self, items: Iterable[T], class_of: Callable[[T], str]) -> list[T]:
        """Drop items of suppressed classes while the gate is active."""
        if not self.active:
            return list(items)
        return [item for item in items if class_of(item) not in self._suppress]

    def reset(self) -> None:
        self._recent.clear()
        self._frames = 0
        self.last_probabilities = {}


class YoloSurfaceClassifier:
    """Ultralytics classification model as a SurfaceClassifier (lazy load, BGR input)."""

    def __init__(
        self,
        weights: Any,
        *,
        input_size: int,
        device: str = "cpu",
        weights_sha256: str | None = None,
    ) -> None:
        self._weights = weights
        self._weights_sha256 = weights_sha256
        self._device = device
        self._input_size = input_size
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, device: str | None = None) -> None:
        """Load the weights; `device` (the detectors' resolved device) overrides the default."""
        if device is not None:
            self._device = device
        if self._model is None:
            path = Path(str(self._weights))
            if not path.is_file():
                raise ModelUnavailableError(f"Yüzey sınıflandırıcı ağırlığı bulunamadı: {path}")
            if self._weights_sha256 and (
                compute_file_sha256(path).lower() != self._weights_sha256.lower()
            ):
                raise ModelHashMismatchError(
                    "Yüzey sınıflandırıcı ağırlığının SHA256 özeti beklenen değerle uyuşmuyor."
                )
            from ultralytics import YOLO

            self._model = YOLO(str(path), task="classify")

    @property
    def class_names(self) -> list[str]:
        self.load()
        return [str(n) for n in self._model.names.values()]

    def __call__(self, crop: np.ndarray) -> dict[str, float]:
        self.load()
        result = self._model.predict(
            source=crop, imgsz=self._input_size, device=self._device, verbose=False
        )[0]
        values = result.probs.data.tolist()
        return {str(result.names[i]): float(p) for i, p in enumerate(values)}
