"""Typed domain exceptions for the RoadGuard computer vision package."""


class VisionError(Exception):
    """Base exception for all RoadGuard computer vision errors."""


class ModelUnavailableError(VisionError):
    """Raised when the configured model weights file is missing or cannot be loaded."""


class ModelHashMismatchError(VisionError):
    """Raised when loaded model weights SHA256 does not match configuration."""


class SourceOpenError(VisionError):
    """Raised when an image, video file, or camera stream cannot be opened."""


class DeviceUnavailableError(VisionError):
    """Raised when an explicitly requested compute device (e.g. CUDA) is unavailable."""


class EvidenceWriteError(VisionError):
    """Raised when saving evidence images fails or a path violates safety rules."""
