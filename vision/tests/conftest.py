"""Pytest configuration isolating Ultralytics settings into a temporary writable directory."""

import os
import shutil
import tempfile
from collections.abc import Generator

import pytest

_YOLO_TMP_DIR = tempfile.mkdtemp(prefix="roadguard_yolo_cfg_")
os.environ.setdefault("YOLO_CONFIG_DIR", _YOLO_TMP_DIR)


@pytest.fixture(scope="session", autouse=True)
def _cleanup_yolo_config_dir() -> Generator[None, None, None]:
    yield
    shutil.rmtree(_YOLO_TMP_DIR, ignore_errors=True)
