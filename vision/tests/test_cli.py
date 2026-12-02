"""Tests for standalone CLI entrypoint `python -m roadguard_vision.run`."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from roadguard_vision.run import main

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
SHOWCASE_IMAGE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


def test_cli_help_lists_expected_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0

    captured = capsys.readouterr()
    expected_flags = (
        "--source",
        "--source-type",
        "--model",
        "--device",
        "--output",
        "--conf",
        "--show",
    )
    for flag in expected_flags:
        assert flag in captured.out


def test_cli_invalid_args_and_missing_model_exit_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Invalid confidence threshold
    code_bad_conf = main(["--source", str(SHOWCASE_IMAGE_PATH), "--conf", "1.5"])
    assert code_bad_conf == 2
    err_bad_conf = capsys.readouterr().err
    assert "Hata:" in err_bad_conf
    assert "Traceback" not in err_bad_conf

    # Missing source for explicit image mode
    code_no_source = main(["--source-type", "image"])
    assert code_no_source == 2
    assert "Hata:" in capsys.readouterr().err

    # Missing model weights file -> clean error without traceback
    code_missing_model = main(
        [
            "--source",
            str(SHOWCASE_IMAGE_PATH),
            "--source-type",
            "image",
            "--model",
            str(tmp_path / "does_not_exist.pt"),
            "--device",
            "cpu",
        ]
    )
    assert code_missing_model == 2
    err_missing_model = capsys.readouterr().err
    assert "Hata:" in err_missing_model
    assert "Traceback" not in err_missing_model


@pytest.mark.hardware
def test_cli_real_image_end_to_end_saves_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert REAL_WEIGHTS_PATH.is_file()
    assert SHOWCASE_IMAGE_PATH.is_file()

    out_dir = tmp_path / "cli_img_out"
    exit_code = main(
        [
            "--source",
            str(SHOWCASE_IMAGE_PATH),
            "--source-type",
            "image",
            "--model",
            str(REAL_WEIGHTS_PATH),
            "--device",
            "auto",
            "--conf",
            "0.25",
            "--output",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Analiz Özeti" in out
    assert "IMAGE" in out
    assert "Ölçülen FPS" in out
    assert "Çıkarılan Benzersiz Olay:" in out

    saved_jpegs = list(out_dir.rglob("*.jpg"))
    assert len(saved_jpegs) >= 3  # At least 1 event * (original, annotated, thumbnail)


@pytest.mark.hardware
def test_cli_real_video_end_to_end_respects_max_frames_and_deduplicates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = np.fromfile(str(SHOWCASE_IMAGE_PATH), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert frame is not None
    h, w = frame.shape[:2]

    video_path = tmp_path / "cli_video.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    for _ in range(8):
        writer.write(frame)
    writer.release()

    out_dir = tmp_path / "cli_vid_out"
    exit_code = main(
        [
            "--source",
            str(video_path),
            "--source-type",
            "video",
            "--model",
            str(REAL_WEIGHTS_PATH),
            "--device",
            "auto",
            "--conf",
            "0.25",
            "--min-track-frames",
            "2",
            "--max-frames",
            "6",
            "--output",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "VIDEO" in out
    assert "İşlenen Kare        : 6" in out
    assert "Elenen Doğrulanmamış Takip:" in out
    assert len(list(out_dir.rglob("*.jpg"))) >= 3


def test_cli_python_module_help_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "roadguard_vision.run", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--source-type" in proc.stdout
