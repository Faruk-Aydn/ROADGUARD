"""Tests for compute device resolution (GPU CUDA & CPU fallback) and SHA256 hashing."""

from pathlib import Path

import pytest
import torch

from roadguard_vision.config import compute_file_sha256, resolve_device
from roadguard_vision.errors import DeviceUnavailableError


def test_resolve_device_supports_auto_cuda_and_cpu_fallback() -> None:
    assert resolve_device("cpu", cuda_available=True) == "cpu"
    assert resolve_device("auto", cuda_available=True) == "cuda:0"
    assert resolve_device("auto", cuda_available=False) == "cpu"
    assert resolve_device("cuda", cuda_available=True) == "cuda:0"

    with pytest.raises(DeviceUnavailableError):
        resolve_device("cuda", cuda_available=False)

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu", cuda_available=False)


def test_compute_file_sha256_is_deterministic(tmp_path: Path) -> None:
    sample = tmp_path / "weights.bin"
    sample.write_bytes(b"roadguard-weights-sample")
    digest1 = compute_file_sha256(sample, chunk_size=4)
    digest2 = compute_file_sha256(sample)
    assert digest1 == digest2
    assert len(digest1) == 64


def test_pytorch_cpu_execution() -> None:
    device = torch.device(resolve_device("cpu"))
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[2.0, 0.0], [1.0, 2.0]], device=device)
    result = (a @ b).tolist()
    assert result == [[4.0, 4.0], [10.0, 8.0]]


@pytest.mark.hardware
def test_pytorch_real_cuda_gpu_execution() -> None:
    assert torch.cuda.is_available(), "RTX 3050 CUDA GPU must be available in PyTorch."
    device = torch.device(resolve_device("cuda"))
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[2.0, 0.0], [1.0, 2.0]], device=device)
    torch.cuda.synchronize()
    result = (a @ b).cpu().tolist()
    assert result == [[4.0, 4.0], [10.0, 8.0]]
