"""CUDA-synchronized RTX 3050 inference latency, FPS, and VRAM benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from roadguard_vision.config import PipelineConfig, resolve_device


@dataclass(frozen=True, slots=True)
class ImageSizeBenchmark:
    """Measured inference timing and VRAM usage for a single input resolution."""

    imgsz: int
    warmup_runs: int
    measured_runs: int
    cold_first_inference_ms: float | None
    avg_inference_ms: float | None
    min_inference_ms: float | None
    max_inference_ms: float | None
    p50_inference_ms: float | None
    p95_inference_ms: float | None
    steady_state_fps: float | None
    allocated_vram_mb: float | None
    peak_vram_mb: float | None
    oom_error: str | None = None


@dataclass(frozen=True, slots=True)
class GpuBenchmarkReport:
    """Full RTX 3050 / CPU inference benchmark across configured input image sizes."""

    weights_path: str
    device: str
    gpu_name: str | None
    total_vram_mb: float | None
    model_load_ms: float
    conf: float
    iou: float
    image_source: str
    benchmarks: tuple[ImageSizeBenchmark, ...]


def _load_benchmark_image(image_path: Path | None) -> tuple[np.ndarray, str]:
    if image_path is not None:
        resolved = image_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Benchmark görseli bulunamadı: {resolved}")
        raw = np.fromfile(str(resolved), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError(f"Benchmark görseli çözümlenemedi: {resolved}")
        return frame, resolved.name

    synthetic = np.full((720, 1280, 3), 115, dtype=np.uint8)
    return synthetic, "synthetic_1280x720"


def _sync_if_cuda(is_cuda: bool) -> None:
    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def run_gpu_benchmark(
    weights_path: Path | str,
    *,
    image_path: Path | str | None = None,
    imgsz_list: tuple[int, ...] = (416, 640, 800, 960),
    warmup_runs: int = 10,
    measured_runs: int = 50,
    conf: float | None = None,
    iou: float | None = None,
    device: str = "auto",
) -> GpuBenchmarkReport:
    """Measure model load time, cold start, steady-state FPS, and VRAM across image sizes."""
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights}")
    if warmup_runs < 1 or measured_runs < 1:
        raise ValueError("warmup_runs and measured_runs must both be >= 1.")

    defaults = PipelineConfig()
    effective_conf = conf if conf is not None else defaults.confidence_threshold
    effective_iou = iou if iou is not None else defaults.iou_threshold
    resolved_dev = resolve_device(device)
    is_cuda = resolved_dev.startswith("cuda")

    frame, source_label = _load_benchmark_image(
        Path(image_path) if image_path else None
    )

    gpu_name: str | None = None
    total_vram_mb: float | None = None
    if is_cuda and torch.cuda.is_available():
        dev_idx = 0 if ":" not in resolved_dev else int(resolved_dev.split(":")[1])
        props = torch.cuda.get_device_properties(dev_idx)
        gpu_name = props.name
        total_vram_mb = round(props.total_memory / (1024 * 1024), 2)
        torch.cuda.empty_cache()

    from ultralytics import YOLO

    t_load_start = time.perf_counter()
    model = YOLO(str(weights))
    model.to(resolved_dev)
    _sync_if_cuda(is_cuda)
    model_load_ms = round((time.perf_counter() - t_load_start) * 1000.0, 2)

    size_results: list[ImageSizeBenchmark] = []
    for imgsz in imgsz_list:
        if is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            # 1. Measure cold first inference separately from steady-state throughput.
            _sync_if_cuda(is_cuda)
            t_cold0 = time.perf_counter()
            model.predict(
                source=frame,
                imgsz=imgsz,
                conf=effective_conf,
                iou=effective_iou,
                device=resolved_dev,
                batch=1,
                verbose=False,
            )
            _sync_if_cuda(is_cuda)
            cold_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

            # 2. Warmup passes (not included in steady-state averages).
            for _ in range(warmup_runs):
                model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=effective_conf,
                    iou=effective_iou,
                    device=resolved_dev,
                    batch=1,
                    verbose=False,
                )
            _sync_if_cuda(is_cuda)

            # 3. Steady-state synchronized inference measurements.
            latencies_ms: list[float] = []
            for _ in range(measured_runs):
                _sync_if_cuda(is_cuda)
                t0 = time.perf_counter()
                model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=effective_conf,
                    iou=effective_iou,
                    device=resolved_dev,
                    batch=1,
                    verbose=False,
                )
                _sync_if_cuda(is_cuda)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            sorted_lat = sorted(latencies_ms)
            avg_ms = sum(latencies_ms) / len(latencies_ms)
            steady_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

            alloc_mb: float | None = None
            peak_mb: float | None = None
            if is_cuda and torch.cuda.is_available():
                alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

            size_results.append(
                ImageSizeBenchmark(
                    imgsz=imgsz,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                    cold_first_inference_ms=cold_ms,
                    avg_inference_ms=round(avg_ms, 2),
                    min_inference_ms=round(sorted_lat[0], 2),
                    max_inference_ms=round(sorted_lat[-1], 2),
                    p50_inference_ms=round(_percentile(sorted_lat, 50.0), 2),
                    p95_inference_ms=round(_percentile(sorted_lat, 95.0), 2),
                    steady_state_fps=round(steady_fps, 2),
                    allocated_vram_mb=alloc_mb,
                    peak_vram_mb=peak_mb,
                )
            )
        except torch.cuda.OutOfMemoryError as exc:
            if is_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
            size_results.append(
                ImageSizeBenchmark(
                    imgsz=imgsz,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                    cold_first_inference_ms=None,
                    avg_inference_ms=None,
                    min_inference_ms=None,
                    max_inference_ms=None,
                    p50_inference_ms=None,
                    p95_inference_ms=None,
                    steady_state_fps=None,
                    allocated_vram_mb=None,
                    peak_vram_mb=None,
                    oom_error=str(exc)[:200],
                )
            )

    return GpuBenchmarkReport(
        weights_path=str(weights),
        device=resolved_dev,
        gpu_name=gpu_name,
        total_vram_mb=total_vram_mb,
        model_load_ms=model_load_ms,
        conf=effective_conf,
        iou=effective_iou,
        image_source=source_label,
        benchmarks=tuple(size_results),
    )
