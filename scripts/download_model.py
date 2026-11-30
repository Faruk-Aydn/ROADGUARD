"""Download pre-trained RoadGuard RDD2022 YOLO weights and inspect real metadata."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

WEIGHTS_URL = "https://huggingface.co/dronefreak/rdd2022-yolov8s/resolve/main/best.pt"
SHOWCASE_URL = (
    "https://huggingface.co/dronefreak/rdd2022-yolov8s/resolve/main/rdd2022_yolov8s_showcase.jpg"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
DEFAULT_SHOWCASE_PATH = REPO_ROOT / "data" / "samples" / "rdd2022_showcase.jpg"


def download_file(url: str, destination: Path, *, force: bool = False) -> Path:
    """Download a file to `destination` via streaming without buffering all bytes in RAM."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"Already exists: {destination}")
        return destination

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp_path.replace(destination)
    return destination


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RDD2022 YOLOv8s weights and verify.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument(
        "--include-showcase",
        action="store_true",
        help="Also download the publisher's road damage showcase image into data/samples/.",
    )
    args = parser.parse_args()

    weights_path = download_file(WEIGHTS_URL, DEFAULT_WEIGHTS_PATH, force=args.force)
    digest = sha256_file(weights_path)
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"WEIGHTS_PATH: {weights_path}")
    print(f"WEIGHTS_SIZE_MB: {size_mb:.2f}")
    print(f"WEIGHTS_SHA256: {digest}")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    print(f"MODEL_NAMES: {model.names}")

    if args.include_showcase:
        showcase_path = download_file(SHOWCASE_URL, DEFAULT_SHOWCASE_PATH, force=args.force)
        print(f"SHOWCASE_PATH: {showcase_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
