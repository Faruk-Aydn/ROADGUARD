"""Abstract detector interface isolating inference engine details from the pipeline."""

from abc import ABC, abstractmethod
from typing import Any

from roadguard_vision.types import Detection, TrackedDetection


class BaseDetector(ABC):
    """Contract implemented by concrete road damage detection and tracking backends."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when weights are verified and loaded into memory."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Return resolved compute device (`cuda:0` or `cpu`)."""

    @property
    @abstractmethod
    def model_names(self) -> dict[int, str]:
        """Return verified class index-to-name mapping read from the loaded model."""

    @abstractmethod
    def load(self) -> None:
        """Load weights, verify integrity and class mapping, and prepare compute device."""

    @abstractmethod
    def detect(self, image: Any) -> list[Detection]:
        """Run single-frame object detection without tracking."""

    @abstractmethod
    def track(self, image: Any) -> list[TrackedDetection]:
        """Run detection plus multi-frame tracking, returning persistent track IDs."""

    @abstractmethod
    def reset_tracker(self) -> None:
        """Reset internal tracker state between independent video/camera sessions."""

    @abstractmethod
    def close(self) -> None:
        """Release loaded model resources and GPU cache cleanly."""
