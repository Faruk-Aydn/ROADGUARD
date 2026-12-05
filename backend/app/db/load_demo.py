"""Load presentation data: run sample road images through the real worker as DEMO sessions.

Usage (worker must be running so queued jobs are processed):

    python -m app.db.load_demo C:/path/to/images --count 40

Detections come from real model inference on the given images. The coordinates are
synthetic (clustered around --center so the map, recurrence scoring and dashboards have
something to show), which is why every session is stored as DEMO: the UI labels DEMO data
and the dashboard counts it separately. Never use this for field data.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

from sqlalchemy import select

from app.core.config import get_settings
from app.core.errors import AppError
from app.db.session import create_db_engine, create_session_factory
from app.models.enums import SourceType, UserRole
from app.models.user import User
from app.services.analysis_service import AnalysisService, is_image_filename
from app.services.job_queue import JobQueueService
from app.services.storage_service import StorageService

DEFAULT_CENTER = (39.9208, 32.8541)  # Ankara, Kizilay
_EARTH_RADIUS_M = 6_371_000.0
_CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def _offset(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    dlat = math.degrees(north_m / _EARTH_RADIUS_M)
    dlon = math.degrees(east_m / (_EARTH_RADIUS_M * math.cos(math.radians(lat))))
    return round(lat + dlat, 6), round(lon + dlon, 6)


def demo_points(
    count: int,
    *,
    center: tuple[float, float] = DEFAULT_CENTER,
    radius_km: float = 4.0,
    spots: int = 8,
    jitter_m: float = 5.0,  # recurrence radius is 15 m (config/priority.yaml)
    seed: int = 7,
) -> list[tuple[float, float]]:
    """Deterministic coordinates grouped into `spots` road segments (for recurrence)."""
    rng = random.Random(seed)
    centers = []
    for _ in range(max(1, spots)):
        dist = radius_km * 1000 * math.sqrt(rng.random())
        angle = rng.uniform(0, 2 * math.pi)
        centers.append(_offset(*center, dist * math.cos(angle), dist * math.sin(angle)))
    points = []
    for i in range(count):
        base = centers[i % len(centers)]
        points.append(
            _offset(*base, rng.uniform(-jitter_m, jitter_m), rng.uniform(-jitter_m, jitter_m))
        )
    return points


def pick_images(folder: Path, count: int, seed: int = 7) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and is_image_filename(p.name))
    if not files:
        raise FileNotFoundError(f"No .jpg/.png images in {folder}")
    labels = folder.parent.parent / "labels" / folder.name
    if labels.is_dir():  # YOLO layout: prefer images that contain damage
        damaged = [
            p
            for p in files
            if (labels / f"{p.stem}.txt").is_file()
            and (labels / f"{p.stem}.txt").stat().st_size > 0
        ]
        files = damaged or files
    rng = random.Random(seed)
    return rng.sample(files, min(count, len(files)))


def _owner(db, email: str | None) -> User:  # noqa: ANN001
    query = select(User).where(User.is_active.is_(True))
    query = (
        query.where(User.email == email.strip().lower())
        if email
        else query.where(User.role == UserRole.ADMIN.value).order_by(User.id)
    )
    user = db.execute(query).scalars().first()
    if user is None:
        raise LookupError("No matching active user (create one with app.db.seed).")
    return user


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", type=Path, help="Folder with road images")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--email", help="Owner account (default: first active ADMIN)")
    parser.add_argument("--center", default=f"{DEFAULT_CENTER[0]},{DEFAULT_CENTER[1]}")
    parser.add_argument("--radius-km", type=float, default=4.0)
    parser.add_argument("--spots", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=900.0,
        help="Seconds to wait for the worker to free queue slots",
    )
    args = parser.parse_args(argv)

    try:
        center = tuple(float(v) for v in args.center.split(","))
        images = pick_images(args.images, args.count, args.seed)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    points = demo_points(
        len(images),
        center=center,
        radius_km=args.radius_km,  # type: ignore[arg-type]
        spots=args.spots,
        seed=args.seed,
    )

    settings = get_settings()
    storage = StorageService(
        settings.resolved_storage_root,
        max_image_bytes=settings.max_image_upload_mb * 1024 * 1024,
        max_video_bytes=settings.max_video_upload_mb * 1024 * 1024,
        min_free_disk_bytes=settings.min_free_disk_mb * 1024 * 1024,
    )
    service = AnalysisService(
        storage,
        JobQueueService(),
        max_pending_jobs_per_user=settings.max_pending_jobs_per_user,
        default_max_attempts=settings.default_max_job_attempts,
    )
    factory = create_session_factory(create_db_engine(settings.database_url))

    created = 0
    for image, (lat, lon) in zip(images, points, strict=True):
        deadline = time.monotonic() + args.wait_timeout
        while True:
            with factory() as db:
                try:
                    user = _owner(db, args.email)
                    with image.open("rb") as fh:
                        session = service.create_analysis(
                            db,
                            user=user,
                            file_stream=fh,
                            original_filename=image.name,
                            source_type=SourceType.DEMO,
                            content_type=_CONTENT_TYPES.get(image.suffix.lower()),
                            latitude=lat,
                            longitude=lon,
                        )
                    created += 1
                    print(f"[{created}/{len(images)}] session {session.id}: {image.name}")
                    break
                except LookupError as exc:
                    print(f"ERROR: {exc}", file=sys.stderr)
                    return 1
                except AppError as exc:
                    if exc.code != "TOO_MANY_PENDING_ANALYSES":
                        print(f"SKIP {image.name}: {exc.message}", file=sys.stderr)
                        break
            if time.monotonic() > deadline:
                print(
                    "ERROR: queue is full and not draining - is the worker running?",
                    file=sys.stderr,
                )
                return 2
            time.sleep(2)
    print(f"Queued {created} DEMO analyses; the worker writes detections as it processes them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
