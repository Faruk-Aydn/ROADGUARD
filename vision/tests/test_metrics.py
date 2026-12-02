"""Tests for MetricsTracker real timing, edge cases, and CUDA/CPU paths."""

import time

import pytest
import torch

from roadguard_vision.pipeline import MetricsTracker


def test_metrics_zero_and_single_frame_edge_cases() -> None:
    tracker = MetricsTracker(device="cpu", window_size=5)
    empty = tracker.summary()
    assert empty.frames_processed == 0
    assert empty.avg_fps == 0.0
    assert empty.avg_inference_ms == 0.0

    t_frame = tracker.start_frame()
    t_inf = tracker.measure_inference_start()
    time.sleep(0.005)
    inf_ms = tracker.measure_inference_end(t_inf)
    fm = tracker.end_frame(0, t_frame, inf_ms)

    assert fm.frame_index == 0
    assert fm.inference_ms >= 3.0
    assert fm.total_ms >= fm.inference_ms
    assert fm.fps > 0.0

    single = tracker.summary()
    assert single.frames_processed == 1
    assert single.min_inference_ms == pytest.approx(single.max_inference_ms)
    assert single.p50_inference_ms == pytest.approx(single.p95_inference_ms)


def test_metrics_multi_frame_percentiles_and_reset() -> None:
    tracker = MetricsTracker(device="cpu", window_size=3)
    for idx, delay_s in enumerate((0.004, 0.008, 0.012, 0.016)):
        t_frame = tracker.start_frame()
        t_inf = tracker.measure_inference_start()
        time.sleep(delay_s)
        inf_ms = tracker.measure_inference_end(t_inf)
        tracker.end_frame(idx, t_frame, inf_ms)

    summary = tracker.summary()
    assert summary.frames_processed == 4
    assert summary.min_inference_ms <= summary.p50_inference_ms
    assert summary.p50_inference_ms <= summary.p95_inference_ms
    assert summary.p95_inference_ms <= summary.max_inference_ms
    assert summary.avg_fps > 0.0

    tracker.reset()
    assert tracker.summary().frames_processed == 0


@pytest.mark.hardware
def test_metrics_with_cuda_synchronization_on_rtx_3050() -> None:
    assert torch.cuda.is_available()
    tracker = MetricsTracker(device="cuda:0")

    t_frame = tracker.start_frame()
    t_inf = tracker.measure_inference_start()
    a = torch.randn((512, 512), device="cuda:0")
    b = torch.randn((512, 512), device="cuda:0")
    _ = a @ b
    inf_ms = tracker.measure_inference_end(t_inf)
    fm = tracker.end_frame(0, t_frame, inf_ms)

    assert fm.inference_ms > 0.0
    assert fm.total_ms >= fm.inference_ms
