"""Abstract frame source interface shared by image, video, and camera readers."""

from abc import ABC, abstractmethod
from types import TracebackType

from roadguard_vision.types import FramePacket, SourceType


class FrameSource(ABC):
    """Unified context-managed frame ingestion source."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Return True while the underlying media resource is open."""

    @property
    @abstractmethod
    def source_type(self) -> SourceType:
        """Return canonical SourceType for frames produced by this source."""

    @property
    def is_single_frame(self) -> bool:
        """True for still images: detected once, without tracking/deduplication."""
        return False

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Return human-readable source identifier (file name or camera index)."""

    @abstractmethod
    def open(self) -> None:
        """Open the underlying image, video, or camera device."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Read the next frame packet, or return None when stream ends."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture handles safely and idempotently."""

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.close()
