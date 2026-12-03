"""Resilient download, MD5/CRC verification, and path-safe extraction for official RDD2022."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import posixpath
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/21431547"
USER_AGENT = "RoadGuard-A6.2.2/1.0"
DEFAULT_MIN_FREE_GB = 60.0
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def ensure_safe_target_root(
    root_dir: Path | str,
    *,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Ensure download root is outside OneDrive and resides on a volume with sufficient free space."""
    root = Path(root_dir).resolve()
    if any(part.lower() == "onedrive" for part in root.parts):
        raise ValueError(
            f"Veri seti OneDrive altında saklanamaz: {root}. Yerel bir dizin (ör. C:\\RoadGuardData\\RDD2022) seçin."
        )

    probe = root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent

    usage = disk_usage_fn(probe)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    used_gb = usage.used / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Yetersiz disk alanı ({probe}): boş={free_gb:.2f} GB < gereken={min_free_gb:.2f} GB"
        )

    return {
        "root": str(root),
        "volume_probe": str(probe),
        "total_gb": round(total_gb, 2),
        "used_gb": round(used_gb, 2),
        "free_gb": round(free_gb, 2),
        "min_required_gb": min_free_gb,
        "outside_onedrive": True,
    }


def fetch_figshare_article_metadata(
    article_api_url: str = FIGSHARE_ARTICLE_API,
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Fetch official Figshare article metadata including license, byte sizes, MD5, and URLs."""
    req = urllib.request.Request(article_api_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files = [
        {
            "name": str(item["name"]),
            "size": int(item["size"]),
            "computed_md5": item.get("computed_md5"),
            "download_url": str(item["download_url"]),
        }
        for item in data.get("files", [])
    ]
    return {
        "article_id": data.get("id"),
        "title": data.get("title"),
        "doi": data.get("doi"),
        "license": (data.get("license") or {}).get("name"),
        "files": files,
    }


def compute_md5_and_size(
    path: Path, *, chunk_size: int = 4 * 1024 * 1024
) -> tuple[str, int]:
    """Compute MD5 hex digest and exact byte size in streaming mode."""
    md5 = hashlib.md5()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            md5.update(chunk)
            total += len(chunk)
    return md5.hexdigest(), total


def download_file_with_resume(
    url: str,
    dest_path: Path,
    *,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    max_retries: int = 5,
    chunk_size: int = 4 * 1024 * 1024,
    progress_interval_bytes: int = 256 * 1024 * 1024,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download a file with `.part` staging, HTTP Range resume, size validation, and MD5 check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    if dest_path.is_file():
        actual_md5, actual_size = compute_md5_and_size(dest_path, chunk_size=chunk_size)
        size_ok = expected_size is None or actual_size == expected_size
        md5_ok = expected_md5 is None or actual_md5.lower() == expected_md5.lower()
        if size_ok and md5_ok:
            print(
                f"[SKIP] {dest_path.name} zaten doğrulanmış ({actual_size} B, md5={actual_md5}).",
                flush=True,
            )
            return {
                "file": dest_path.name,
                "path": str(dest_path),
                "status": "already_verified",
                "expected_size": expected_size,
                "actual_size": actual_size,
                "expected_md5": expected_md5,
                "actual_md5": actual_md5,
                "resumed_from_bytes": 0,
                "retries_used": 0,
            }
        raise FileExistsError(
            f"Hedef dosya mevcut ancak beklenen boyut/MD5 ile uyuşmuyor: {dest_path} "
            f"(size={actual_size} vs {expected_size}, md5={actual_md5} vs {expected_md5})"
        )

    retries_used = 0
    initial_offset = part_path.stat().st_size if part_path.is_file() else 0
    if expected_size is not None and initial_offset > expected_size:
        part_path.unlink()
        initial_offset = 0

    for attempt in range(max_retries + 1):
        offset = part_path.stat().st_size if part_path.is_file() else 0
        if expected_size is not None and offset == expected_size and offset > 0:
            break

        headers = {"User-Agent": USER_AGENT}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                if offset > 0 and status_code == 200:
                    # Server ignored Range header; restart clean write from byte 0
                    mode = "wb"
                    downloaded = 0
                elif offset > 0 and status_code == 206:
                    mode = "ab"
                    downloaded = offset
                else:
                    mode = "wb"
                    downloaded = 0

                last_reported = downloaded
                with part_path.open(mode) as out_handle:
                    while True:
                        block = resp.read(chunk_size)
                        if not block:
                            break
                        out_handle.write(block)
                        downloaded += len(block)
                        if (downloaded - last_reported) >= progress_interval_bytes:
                            pct = (
                                f" ({100.0 * downloaded / expected_size:.1f}%)"
                                if expected_size
                                else ""
                            )
                            print(
                                f"[PROGRESS] {dest_path.name}: {downloaded / 1024**3:.2f} GB{pct}",
                                flush=True,
                            )
                            last_reported = downloaded
            break
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"İndirme {max_retries + 1} denemede başarısız oldu ({dest_path.name}): {exc}"
                ) from exc
            retries_used += 1
            wait_sec = min(30, 2**attempt)
            print(
                f"[RETRY {retries_used}/{max_retries}] {dest_path.name} hatası: {exc}; {wait_sec}s bekleniyor...",
                flush=True,
            )
            time.sleep(wait_sec)

    actual_md5, actual_size = compute_md5_and_size(part_path, chunk_size=chunk_size)
    if expected_size is not None and actual_size != expected_size:
        raise RuntimeError(
            f"İndirilen boyut uyuşmuyor ({dest_path.name}): beklenen={expected_size}, gerçek={actual_size}. "
            f"Devam etmek için .part dosyası korundu: {part_path}"
        )
    if expected_md5 is not None and actual_md5.lower() != expected_md5.lower():
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 doğrulaması başarısız ({dest_path.name}): beklenen={expected_md5}, gerçek={actual_md5}"
        )

    os.replace(part_path, dest_path)
    print(f"[VERIFIED] {dest_path.name}: {actual_size} B, md5={actual_md5}", flush=True)
    return {
        "file": dest_path.name,
        "path": str(dest_path),
        "status": "downloaded_verified",
        "expected_size": expected_size,
        "actual_size": actual_size,
        "expected_md5": expected_md5,
        "actual_md5": actual_md5,
        "resumed_from_bytes": initial_offset,
        "retries_used": retries_used,
    }


def _validate_zip_member_relpath(raw_name: str, extract_root: Path) -> Path:
    normalized = raw_name.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        raise ValueError(f"Güvensiz mutlak arşiv yolu reddedildi: {raw_name!r}")

    drive, _ = os.path.splitdrive(raw_name)
    if drive or PureWindowsPath(raw_name).is_absolute():
        raise ValueError(f"Sürücü/mutlak arşiv yolu reddedildi: {raw_name!r}")

    clean_posix = posixpath.normpath(normalized)
    parts = [part for part in clean_posix.split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        raise ValueError(f"Path traversal içeren arşiv yolu reddedildi: {raw_name!r}")

    resolved_root = extract_root.resolve()
    target = (resolved_root / Path(*parts)).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Arşiv yolu hedef dizin dışına taşıyor: {raw_name!r}"
        ) from exc
    return target


def verify_zip_integrity(zip_path: Path) -> dict[str, Any]:
    """Verify every ZIP member header and CRC32 checksum via `ZipFile.testzip()`."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP arşivi bulunamadı: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        bad_member = zf.testzip()
        if bad_member is not None:
            raise zipfile.BadZipFile(
                f"ZIP CRC bütünlük hatası tespit edildi: {bad_member}"
            )

        file_infos = [info for info in infos if not info.is_dir()]
        dir_count = len(infos) - len(file_infos)
        total_uncompressed = sum(info.file_size for info in file_infos)
        return {
            "zip_path": str(zip_path),
            "zip_size_bytes": zip_path.stat().st_size,
            "total_entries": len(infos),
            "directory_entries": dir_count,
            "file_entries": len(file_infos),
            "uncompressed_total_bytes": total_uncompressed,
            "crc_test_passed": True,
        }


def safe_extract_zip(
    zip_path: Path,
    extract_dir: Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
) -> dict[str, Any]:
    """Validate member paths/CRCs and extract archive cleanly without blind overwrites."""
    zip_stats = verify_zip_integrity(zip_path)
    extract_root = Path(extract_dir).resolve()
    extract_root.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    reused_identical_files = 0
    image_count = 0
    xml_count = 0
    other_count = 0
    split_counts: Counter[str] = Counter()
    country_counts: Counter[str] = Counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        validated_targets: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in infos:
            target = _validate_zip_member_relpath(info.filename, extract_root)
            validated_targets.append((info, target))

        for info, target in validated_targets:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                existing_size = target.stat().st_size
                if existing_size == info.file_size:
                    reused_identical_files += 1
                else:
                    raise FileExistsError(
                        f"Hedef dosya farklı boyutta zaten mevcut, kontrolsüz üzerine yazılmadı: {target} "
                        f"(existing={existing_size}, zip={info.file_size})"
                    )
            else:
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=chunk_size)
                extracted_files += 1

            rel_parts = target.relative_to(extract_root).parts
            # Support both RDD2022/<Country>/train/... and <Country>/train/...
            country = None
            split_tag = "other"
            for idx, part in enumerate(rel_parts[:-1]):
                if part.lower() in {"train", "test", "val"}:
                    split_tag = part.lower()
                    if idx >= 1:
                        country = rel_parts[idx - 1]
                    break
            if country:
                country_counts[f"{country}:{split_tag}"] += 1
            split_counts[split_tag] += 1

            suffix = target.suffix.lower()
            if suffix in _IMAGE_SUFFIXES:
                image_count += 1
            elif suffix == ".xml":
                xml_count += 1
            else:
                other_count += 1

    return {
        "zip_integrity": zip_stats,
        "extract_root": str(extract_root),
        "extracted_new_files": extracted_files,
        "reused_identical_files": reused_identical_files,
        "total_files": extracted_files + reused_identical_files,
        "image_files": image_count,
        "xml_files": xml_count,
        "other_files": other_count,
        "by_split_tag": dict(sorted(split_counts.items())),
        "by_country_and_split": dict(sorted(country_counts.items())),
    }


def extract_nested_country_zips(
    extract_dir: Path,
    raw_countries_dir: Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
) -> dict[str, Any]:
    """Verify CRC and extract nested country ZIP archives, relocating original country ZIPs cleanly."""
    extract_root = Path(extract_dir).resolve()
    nested_zips = sorted(extract_root.rglob("*.zip"))
    if not nested_zips:
        return {
            "nested_zip_count": 0,
            "nested_archives": [],
            "total_files": 0,
            "image_files": 0,
            "xml_files": 0,
            "other_files": 0,
            "by_split_tag": {},
            "by_country_and_split": {},
        }

    raw_countries_dir.mkdir(parents=True, exist_ok=True)
    nested_reports: list[dict[str, Any]] = []
    agg_split: Counter[str] = Counter()
    agg_country: Counter[str] = Counter()
    total_files = 0
    total_images = 0
    total_xmls = 0
    total_others = 0

    for inner_zip in nested_zips:
        print(f"[EXTRACT] Ülke arşivi CRC + açma: {inner_zip.name}", flush=True)
        stats = safe_extract_zip(inner_zip, inner_zip.parent, chunk_size=chunk_size)
        dest_zip = raw_countries_dir / inner_zip.name
        if not dest_zip.exists():
            shutil.move(str(inner_zip), str(dest_zip))
        elif dest_zip.stat().st_size == inner_zip.stat().st_size:
            inner_zip.unlink()
        else:
            raise FileExistsError(
                f"Hedef ülke arşivi farklı boyutta zaten mevcut: {dest_zip}"
            )

        stats["archived_zip_path"] = str(dest_zip)
        nested_reports.append({"archive": inner_zip.name, **stats})
        total_files += stats["total_files"]
        total_images += stats["image_files"]
        total_xmls += stats["xml_files"]
        total_others += stats["other_files"]
        agg_split.update(stats["by_split_tag"])
        agg_country.update(stats["by_country_and_split"])

    return {
        "nested_zip_count": len(nested_reports),
        "nested_archives": nested_reports,
        "total_files": total_files,
        "image_files": total_images,
        "xml_files": total_xmls,
        "other_files": total_others,
        "by_split_tag": dict(sorted(agg_split.items())),
        "by_country_and_split": dict(sorted(agg_country.items())),
    }


def run_rdd2022_download_and_extract(
    root_dir: Path | str,
    *,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    skip_extract: bool = False,
) -> dict[str, Any]:
    """Orchestrate disk checks, Figshare API lookup, resumed downloads, CRC verify, and safe extraction."""
    root_resolved = Path(root_dir).resolve()
    raw_zip_candidate = root_resolved / "raw" / "RDD2022_released_through_CRDDC2022.zip"
    effective_min_free = 15.0 if raw_zip_candidate.is_file() else min_free_gb
    disk_before = ensure_safe_target_root(root_dir, min_free_gb=effective_min_free)
    root = Path(disk_before["root"])
    raw_dir = root / "raw"
    extracted_dir = root / "extracted"
    raw_dir.mkdir(parents=True, exist_ok=True)

    metadata = fetch_figshare_article_metadata()
    downloaded_items: list[dict[str, Any]] = []
    main_zip_path: Path | None = None

    for item in metadata["files"]:
        dest = raw_dir / item["name"]
        dl_res = download_file_with_resume(
            item["download_url"],
            dest,
            expected_size=item["size"],
            expected_md5=item.get("computed_md5"),
        )
        downloaded_items.append(dl_res)
        if item["name"].lower().endswith(".zip"):
            main_zip_path = dest

    if main_zip_path is None:
        raise RuntimeError("Figshare kaydında beklenen ana ZIP arşivi bulunamadı.")

    disk_after_dl = shutil.disk_usage(root)
    download_stats_path = raw_dir / "download_stats.json"
    if download_stats_path.is_file() and all(
        f["status"] == "already_verified" for f in downloaded_items
    ):
        download_stats = json.loads(download_stats_path.read_text(encoding="utf-8"))
    else:
        download_stats = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "article": {
                "id": metadata["article_id"],
                "title": metadata["title"],
                "doi": metadata["doi"],
                "license": metadata["license"],
            },
            "disk_before": disk_before,
            "disk_after_download_free_gb": round(disk_after_dl.free / (1024**3), 2),
            "files": downloaded_items,
        }
        download_stats_path.write_text(
            json.dumps(download_stats, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    extraction_stats: dict[str, Any] | None = None
    if not skip_extract:
        outer_stats = safe_extract_zip(main_zip_path, extracted_dir)
        nested_stats = extract_nested_country_zips(extracted_dir, raw_dir / "countries")
        disk_after_ext = shutil.disk_usage(root)
        extraction_stats = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "disk_after_extract_free_gb": round(disk_after_ext.free / (1024**3), 2),
            "outer_archive": outer_stats,
            "nested_country_archives": nested_stats,
            "total_files": nested_stats["total_files"]
            if nested_stats["nested_zip_count"] > 0
            else outer_stats["total_files"],
            "image_files": nested_stats["image_files"]
            if nested_stats["nested_zip_count"] > 0
            else outer_stats["image_files"],
            "xml_files": nested_stats["xml_files"]
            if nested_stats["nested_zip_count"] > 0
            else outer_stats["xml_files"],
            "by_split_tag": nested_stats["by_split_tag"]
            if nested_stats["nested_zip_count"] > 0
            else outer_stats["by_split_tag"],
            "by_country_and_split": nested_stats["by_country_and_split"]
            if nested_stats["nested_zip_count"] > 0
            else outer_stats["by_country_and_split"],
        }
        (raw_dir / "extraction_stats.json").write_text(
            json.dumps(extraction_stats, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return {"download": download_stats, "extraction": extraction_stats}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for RDD2022 safe downloader and extractor."""
    parser = argparse.ArgumentParser(
        description="Resmî Figshare RDD2022 arşivini kesintiye dayanıklı indirir, doğrular ve açar.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(r"C:\RoadGuardData\RDD2022"),
        help="OneDrive dışı yerel veri seti kök dizini (varsayılan: C:\\RoadGuardData\\RDD2022).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help=f"İndirme öncesi gereken minimum boş disk alanı (GB, varsayılan: {DEFAULT_MIN_FREE_GB}).",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Yalnızca indirme ve MD5 doğrulaması yapar; ZIP açma adımını atlar.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for A6.2.2 downloader and extractor."""
    args = parse_args(argv)
    result = run_rdd2022_download_and_extract(
        args.root,
        min_free_gb=args.min_free_gb,
        skip_extract=args.skip_extract,
    )
    print(f"Downloaded files: {len(result['download']['files'])}")
    if result["extraction"]:
        ext = result["extraction"]
        print(
            f"Extracted total_files={ext['total_files']}, "
            f"images={ext['image_files']}, xmls={ext['xml_files']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
