"""Real per-frame latency and FPS measurement with CUDA synchronization."""

import time
from collections import deque
from dataclasses import dataclass

from roadguard_vision.types import FrameMetrics


@dataclass(frozen=True, slots=True)
class MetricsSummary:
    """Aggregated real measurements across processed frames (never fabricated)."""

    frames_processed: int
    avg_fps: float
    avg_inference_ms: float
    min_inference_ms: float
    max_inference_ms: float
    p50_inference_ms: float
    p95_inference_ms: float
    avg_total_ms: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = rank - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


class MetricsTracker:
    """Measures real inference latency, total frame latency, and rolling FPS."""

    def __init__(self, device: str = "cpu", window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._device = device
        self._use_cuda_sync = device.strip().lower().startswith("cuda")
        self._window_total_ms: deque[float] = deque(maxlen=window_size)
        self._inference_history_ms: list[float] = []
        self._total_history_ms: list[float] = []

    def _sync_if_cuda(self) -> None:
        if not self._use_cuda_sync:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    def start_frame(self) -> float:
        """Mark frame processing start timestamp using high-resolution monotonic clock."""
        return time.perf_counter()

    def measure_inference_start(self) -> float:
        """Synchronize GPU (if CUDA active) and return inference start timestamp."""
        self._sync_if_cuda()
        return time.perf_counter()

    def measure_inference_end(self, start_ts: float) -> float:
        """Synchronize GPU (if CUDA active) and return elapsed inference duration in ms."""
        self._sync_if_cuda()
        return max(0.0, (time.perf_counter() - start_ts) * 1000.0)

    def end_frame(
        self,
        frame_index: int,
        frame_start_ts: float,
        inference_ms: float,
    ) -> FrameMetrics:
        """Record total frame elapsed time and compute rolling FPS."""
        elapsed_ms = max(0.001, (time.perf_counter() - frame_start_ts) * 1000.0)
        clamped_inf_ms = max(0.0, float(inference_ms))

        self._window_total_ms.append(elapsed_ms)
        self._inference_history_ms.append(clamped_inf_ms)
        self._total_history_ms.append(elapsed_ms)

        window_avg_ms = sum(self._window_total_ms) / len(self._window_total_ms)
        fps = 1000.0 / window_avg_ms if window_avg_ms > 0 else 0.0

        return FrameMetrics(
            frame_index=frame_index,
            inference_ms=clamped_inf_ms,
            total_ms=elapsed_ms,
            fps=fps,
        )

    def summary(self) -> MetricsSummary:
        """Return aggregated real statistics (zeroes when 0 frames were processed)."""
        count = len(self._total_history_ms)
        if count == 0:
            return MetricsSummary(
                frames_processed=0,
                avg_fps=0.0,
                avg_inference_ms=0.0,
                min_inference_ms=0.0,
                max_inference_ms=0.0,
                p50_inference_ms=0.0,
                p95_inference_ms=0.0,
                avg_total_ms=0.0,
            )

        sorted_inf = sorted(self._inference_history_ms)
        avg_inf = sum(sorted_inf) / count
        avg_total = sum(self._total_history_ms) / count
        avg_fps = 1000.0 / avg_total if avg_total > 0 else 0.0

        return MetricsSummary(
            frames_processed=count,
            avg_fps=avg_fps,
            avg_inference_ms=avg_inf,
            min_inference_ms=sorted_inf[0],
            max_inference_ms=sorted_inf[-1],
            p50_inference_ms=_percentile(sorted_inf, 50.0),
            p95_inference_ms=_percentile(sorted_inf, 95.0),
            avg_total_ms=avg_total,
        )

    def reset(self) -> None:
        """Clear accumulated frame metrics."""
        self._window_total_ms.clear()
        self._inference_history_ms.clear()
        self._total_history_ms.clear()
