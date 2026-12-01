"""Pytest configuration ensuring repository root importability and isolated YOLO settings."""

import os
import shutil
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_YOLO_TMP_DIR = tempfile.mkdtemp(prefix="roadguard_eval_yolo_")
os.environ.setdefault("YOLO_CONFIG_DIR", _YOLO_TMP_DIR)


@pytest.fixture(scope="session", autouse=True)
def _cleanup_yolo_config_dir() -> Generator[None, None, None]:
    yield
    shutil.rmtree(_YOLO_TMP_DIR, ignore_errors=True)
