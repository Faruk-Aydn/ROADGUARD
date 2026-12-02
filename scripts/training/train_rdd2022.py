"""Safe, reproducible YOLOv8 fine-tuning CLI and validation runner for RoadGuard."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_OPTIMIZERS = frozenset({"AdamW", "SGD", "Adam", "RMSProp", "auto"})
_FORBIDDEN_TRAIN_TOKENS = frozenset({"internal_test", "test"})
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
_EXPERIMENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_REQUIRED_KEYS = (
    "model_checkpoint",
    "expected_checkpoint_sha256",
    "dataset_yaml",
    "train_split",
    "val_split",
    "imgsz",
    "batch",
    "workers",
    "cache",
    "device",
    "amp",
    "optimizer",
    "lr0",
    "lrf",
    "cos_lr",
    "weight_decay",
    "warmup_epochs",
    "epochs",
    "patience",
    "mosaic",
    "mixup",
    "close_mosaic",
    "freeze",
    "seed",
    "deterministic",
    "project_dir",
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Validated training hyperparameters and dataset/output paths loaded from YAML."""

    model_checkpoint: str
    expected_checkpoint_sha256: str
    dataset_yaml: str
    train_split: str
    val_split: str
    imgsz: int
    batch: int
    workers: int
    cache: bool | str
    device: str
    amp: bool
    optimizer: str
    lr0: float
    lrf: float
    cos_lr: bool
    weight_decay: float
    warmup_epochs: float
    epochs: int
    patience: int
    mosaic: float
    mixup: float
    close_mosaic: int
    freeze: int
    seed: int
    deterministic: bool
    project_dir: str
    train_manifest: str | None = None


def resolve_repo_path(raw_path: str | Path, *, base_dir: Path = REPO_ROOT) -> Path:
    """Resolve a relative path against `base_dir` (default: repository root) without symlinking."""
    candidate = Path(raw_path)
    return (
        candidate.resolve()
        if candidate.is_absolute()
        else (base_dir / candidate).resolve()
    )


def _require_bool(raw: dict[str, Any], key: str) -> bool:
    val = raw[key]
    if not isinstance(val, bool):
        raise TypeError(f"'{key}' must be a boolean, got {type(val).__name__}.")
    return val


def _require_int(raw: dict[str, Any], key: str, *, min_val: int) -> int:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"'{key}' must be an integer, got {type(val).__name__}.")
    if val < min_val:
        raise ValueError(f"'{key}' must be >= {min_val}, got {val}.")
    return val


def _require_float(
    raw: dict[str, Any],
    key: str,
    *,
    min_val: float,
    max_val: float | None = None,
) -> float:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"'{key}' must be numeric, got {type(val).__name__}.")
    fval = float(val)
    if fval < min_val or (max_val is not None and fval > max_val):
        bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"'{key}' must be {bound}, got {fval}.")
    return fval


def _require_non_empty_str(raw: dict[str, Any], key: str) -> str:
    val = raw[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{key}' must be a non-empty string.")
    return val.strip()


def load_training_config(config_path: Path) -> TrainingConfig:
    """Load and validate a YAML training configuration file."""
    resolved = config_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Training config YAML not found: {resolved}")

    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {resolved}: {exc}") from exc

    if not isinstance(raw, dict):
        raise TypeError(
            f"Training config must be a YAML mapping, got {type(raw).__name__}."
        )

    missing = [key for key in _REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(
            f"Missing required config keys in {resolved}: {', '.join(missing)}"
        )

    cache_val = raw["cache"]
    if not (isinstance(cache_val, bool) or cache_val in {"ram", "disk"}):
        raise ValueError(f"'cache' must be false/true/'ram'/'disk', got {cache_val!r}.")

    optimizer = _require_non_empty_str(raw, "optimizer")
    if optimizer not in _ALLOWED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer '{optimizer}'. Allowed: {sorted(_ALLOWED_OPTIMIZERS)}"
        )

    imgsz = _require_int(raw, "imgsz", min_val=32)
    if imgsz % 32 != 0:
        raise ValueError(
            f"'imgsz' must be a multiple of 32 for YOLO strides, got {imgsz}."
        )

    expected_sha = _require_non_empty_str(raw, "expected_checkpoint_sha256").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError(
            "'expected_checkpoint_sha256' must be a 64-character hex SHA256 digest."
        )

    raw_manifest = raw.get("train_manifest")
    if raw_manifest is not None and (
        not isinstance(raw_manifest, str) or not raw_manifest.strip()
    ):
        raise ValueError(
            "'train_manifest' must be a non-empty string path when provided."
        )

    return TrainingConfig(
        model_checkpoint=_require_non_empty_str(raw, "model_checkpoint"),
        expected_checkpoint_sha256=expected_sha,
        dataset_yaml=_require_non_empty_str(raw, "dataset_yaml"),
        train_split=_require_non_empty_str(raw, "train_split"),
        val_split=_require_non_empty_str(raw, "val_split"),
        imgsz=imgsz,
        batch=_require_int(raw, "batch", min_val=1),
        workers=_require_int(raw, "workers", min_val=0),
        cache=cache_val,
        device=str(raw["device"]).strip() if raw["device"] is not None else "",
        amp=_require_bool(raw, "amp"),
        optimizer=optimizer,
        lr0=_require_float(raw, "lr0", min_val=1e-7, max_val=1.0),
        lrf=_require_float(raw, "lrf", min_val=0.0, max_val=1.0),
        cos_lr=_require_bool(raw, "cos_lr"),
        weight_decay=_require_float(raw, "weight_decay", min_val=0.0, max_val=1.0),
        warmup_epochs=_require_float(raw, "warmup_epochs", min_val=0.0),
        epochs=_require_int(raw, "epochs", min_val=1),
        patience=_require_int(raw, "patience", min_val=0),
        mosaic=_require_float(raw, "mosaic", min_val=0.0, max_val=1.0),
        mixup=_require_float(raw, "mixup", min_val=0.0, max_val=1.0),
        close_mosaic=_require_int(raw, "close_mosaic", min_val=0),
        freeze=_require_int(raw, "freeze", min_val=0),
        seed=_require_int(raw, "seed", min_val=0),
        deterministic=_require_bool(raw, "deterministic"),
        project_dir=_require_non_empty_str(raw, "project_dir"),
        train_manifest=raw_manifest.strip() if isinstance(raw_manifest, str) else None,
    )


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_checkpoint_integrity(weights_path: Path, expected_sha256: str) -> str:
    """Verify baseline checkpoint file existence and SHA256 digest."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model checkpoint file not found: {weights_path}")
    actual = compute_file_sha256(weights_path)
    if actual != expected_sha256.lower():
        raise ValueError(
            f"Checkpoint SHA256 mismatch for {weights_path}: "
            f"expected {expected_sha256.lower()}, got {actual}."
        )
    return actual


def _path_contains_forbidden_test(path_str: str, resolved_path: Path) -> bool:
    tokens = {part.lower() for part in Path(path_str).parts} | {
        part.lower() for part in resolved_path.parts
    }
    stem_tokens = {resolved_path.stem.lower(), Path(path_str).stem.lower()}
    all_tokens = tokens | stem_tokens
    return bool(all_tokens & _FORBIDDEN_TRAIN_TOKENS)


def _verify_split_has_images(split_path: Path, split_label: str) -> None:
    if split_path.is_dir():
        has_img = any(
            item.is_file() and item.suffix.lower() in _IMAGE_EXTENSIONS
            for item in split_path.iterdir()
        )
        if not has_img:
            raise ValueError(
                f"Split directory '{split_label}' contains no image files: {split_path}"
            )
        return
    if split_path.is_file():
        entries = [
            ln.strip()
            for ln in split_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
        if not entries:
            raise ValueError(f"Split manifest '{split_label}' is empty: {split_path}")
        return
    raise FileNotFoundError(
        f"Resolved '{split_label}' split path does not exist: {split_path}"
    )


def validate_dataset_and_splits(
    dataset_yaml_path: Path,
    *,
    train_split: str,
    val_split: str,
) -> dict[str, Any]:
    """Validate dataset YAML, resolve train/val split paths, and reject internal_test training."""
    if not dataset_yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml_path}")

    if train_split.strip().lower() in _FORBIDDEN_TRAIN_TOKENS:
        raise ValueError(
            f"Refusing to use '{train_split}' as train_split: "
            "internal_test/test data must never be used for training."
        )
    if val_split.strip().lower() in _FORBIDDEN_TRAIN_TOKENS:
        raise ValueError(
            f"Refusing to use '{val_split}' as val_split during training: "
            "use the 'val' split for training evaluation and reserve internal_test for final eval."
        )

    try:
        ds_cfg = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid dataset YAML syntax in {dataset_yaml_path}: {exc}"
        ) from exc

    if not isinstance(ds_cfg, dict):
        raise TypeError(f"Dataset YAML must be a mapping: {dataset_yaml_path}")

    raw_root = str(ds_cfg.get("path") or ".")
    root_dir = resolve_repo_path(raw_root, base_dir=dataset_yaml_path.parent)
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {root_dir}")

    if train_split not in ds_cfg:
        raise KeyError(
            f"Train split '{train_split}' missing in dataset YAML: {dataset_yaml_path}"
        )
    if val_split not in ds_cfg:
        raise KeyError(
            f"Validation split '{val_split}' missing in dataset YAML: {dataset_yaml_path}"
        )

    names = ds_cfg.get("names")
    if not isinstance(names, (dict, list)) or len(names) == 0:
        raise ValueError(
            f"Dataset YAML must define non-empty 'names': {dataset_yaml_path}"
        )

    raw_train = str(ds_cfg[train_split]).strip()
    raw_val = str(ds_cfg[val_split]).strip()
    resolved_train = resolve_repo_path(raw_train, base_dir=root_dir)
    resolved_val = resolve_repo_path(raw_val, base_dir=root_dir)

    if not resolved_train.is_relative_to(root_dir):
        raise ValueError(
            f"Train split path '{resolved_train}' escapes dataset root '{root_dir}'."
        )
    if not resolved_val.is_relative_to(root_dir):
        raise ValueError(
            f"Validation split path '{resolved_val}' escapes dataset root '{root_dir}'."
        )

    if _path_contains_forbidden_test(raw_train, resolved_train):
        raise ValueError(
            f"Refusing training path '{resolved_train}': "
            "internal_test/test paths are forbidden as training input."
        )
    if _path_contains_forbidden_test(raw_val, resolved_val):
        raise ValueError(
            f"Refusing validation path '{resolved_val}' during training: "
            "internal_test/test must stay isolated from training."
        )

    if not resolved_train.exists():
        raise FileNotFoundError(
            f"Resolved train split path does not exist: {resolved_train}"
        )
    if not resolved_val.exists():
        raise FileNotFoundError(
            f"Resolved val split path does not exist: {resolved_val}"
        )

    _verify_split_has_images(resolved_train, "train")
    _verify_split_has_images(resolved_val, "val")

    return {
        "dataset_root": root_dir,
        "train_path": resolved_train,
        "val_path": resolved_val,
        "raw_train": raw_train,
        "raw_val": raw_val,
        "names": names,
    }


def validate_train_manifest(
    manifest_path: Path,
    *,
    expected_train_dir: Path,
    dataset_root: Path,
) -> dict[str, Any]:
    """Validate an external train manifest `.txt` without allowing val/internal_test leakage."""
    resolved_manifest = manifest_path.resolve()
    if not resolved_manifest.is_file() or resolved_manifest.suffix.lower() != ".txt":
        raise FileNotFoundError(
            f"Train manifest `.txt` file not found: {resolved_manifest}"
        )
    if not expected_train_dir.is_dir():
        raise NotADirectoryError(
            f"Train manifest requires directory train split, got: {expected_train_dir}"
        )

    raw_lines = [
        ln.strip()
        for ln in resolved_manifest.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        raise ValueError(f"Train manifest is empty: {resolved_manifest}")

    train_root = expected_train_dir.resolve()
    ds_root = dataset_root.resolve()
    labels_dir = (ds_root / "labels" / train_root.name).resolve()
    if not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected train labels directory not found: {labels_dir}"
        )

    existing_images = {
        entry.name
        for entry in os.scandir(train_root)
        if entry.is_file() and Path(entry.name).suffix.lower() in _IMAGE_EXTENSIONS
    }
    existing_label_stems = {
        Path(entry.name).stem
        for entry in os.scandir(labels_dir)
        if entry.is_file() and entry.name.lower().endswith(".txt")
    }

    forbidden_parts = _FORBIDDEN_TRAIN_TOKENS | {"val"}
    seen_unique: set[Path] = set()
    for line in raw_lines:
        cand = Path(line)
        resolved_img = (
            cand.resolve()
            if cand.is_absolute()
            else (resolved_manifest.parent / cand).resolve()
        )
        if resolved_img in seen_unique:
            continue
        seen_unique.add(resolved_img)

        if not resolved_img.is_relative_to(train_root):
            raise ValueError(
                f"Manifest entry '{resolved_img}' escapes train split directory '{train_root}'."
            )
        rel_parts = {p.lower() for p in resolved_img.relative_to(ds_root).parts}
        if rel_parts & forbidden_parts:
            raise ValueError(
                f"Manifest entry '{resolved_img}' references forbidden split path component."
            )
        if resolved_img.suffix.lower() not in _IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension in train manifest: {resolved_img}"
            )
        if resolved_img.parent == train_root:
            if resolved_img.name not in existing_images:
                raise FileNotFoundError(
                    f"Manifest image missing on disk: {resolved_img}"
                )
            if resolved_img.stem not in existing_label_stems:
                raise FileNotFoundError(
                    f"Manifest label `.txt` missing for {resolved_img.name} in {labels_dir}"
                )
        else:
            if not resolved_img.is_file():
                raise FileNotFoundError(
                    f"Manifest image missing on disk: {resolved_img}"
                )
            nested_lbl = (
                ds_root
                / "labels"
                / resolved_img.relative_to(ds_root / "images").with_suffix(".txt")
            )
            if not nested_lbl.is_file():
                raise FileNotFoundError(f"Manifest label `.txt` missing: {nested_lbl}")

    total_entries = len(raw_lines)
    unique_entries = len(seen_unique)
    return {
        "manifest_path": resolved_manifest,
        "total_entries": total_entries,
        "unique_entries": unique_entries,
        "duplicate_entries": total_entries - unique_entries,
    }


def write_resolved_dataset_yaml(
    dataset_yaml_path: Path,
    output_yaml_path: Path,
    *,
    train_split: str,
    val_split: str,
    train_manifest_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write an absolute-path dataset YAML without test/internal_test and re-verify it."""
    info = validate_dataset_and_splits(
        dataset_yaml_path,
        train_split=train_split,
        val_split=val_split,
    )
    train_entry = str(info["raw_train"])
    if train_manifest_path is not None:
        manifest_stats = validate_train_manifest(
            train_manifest_path,
            expected_train_dir=info["train_path"],
            dataset_root=info["dataset_root"],
        )
        train_entry = str(manifest_stats["manifest_path"])

    payload: dict[str, Any] = {
        "path": str(info["dataset_root"]),
        "train": train_entry,
        "val": str(info["raw_val"]),
        "names": info["names"],
    }
    output_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    output_yaml_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    reread = yaml.safe_load(output_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(reread, dict):
        raise TypeError(f"Resolved dataset YAML must be a mapping: {output_yaml_path}")
    if "test" in reread or "internal_test" in reread:
        raise ValueError(
            f"Forbidden test key found in resolved dataset YAML: {output_yaml_path}"
        )
    reread_root = Path(str(reread.get("path") or ""))
    if not reread_root.is_absolute() or reread_root.resolve() != info["dataset_root"]:
        raise ValueError(
            f"Resolved dataset YAML 'path' must be absolute: {output_yaml_path}"
        )
    if reread.get("train") != train_entry or reread.get("val") != info["raw_val"]:
        raise ValueError(
            f"Resolved dataset YAML splits mismatch source: {output_yaml_path}"
        )
    if not reread.get("names"):
        raise ValueError(f"Resolved dataset YAML missing 'names': {output_yaml_path}")

    return output_yaml_path, reread


def validate_output_paths(
    weights_path: Path,
    project_dir: Path,
    experiment_name: str,
) -> Path:
    """Ensure safe experiment naming, zero collision with baseline weights, and no overwrite."""
    clean_name = experiment_name.strip()
    if (
        not clean_name
        or not _EXPERIMENT_NAME_RE.fullmatch(clean_name)
        or clean_name in {".", ".."}
    ):
        raise ValueError(
            f"Invalid experiment name '{experiment_name}'. "
            "Use alphanumeric characters, '_', '-', or '.' without path separators."
        )

    weights_resolved = weights_path.resolve()
    weights_dir = weights_resolved.parent
    project_resolved = project_dir.resolve()
    experiment_dir = (project_resolved / clean_name).resolve()

    if project_resolved == weights_dir or project_resolved.is_relative_to(weights_dir):
        raise ValueError(
            f"Output project_dir ({project_resolved}) must not equal or reside inside "
            f"baseline checkpoint directory ({weights_dir})."
        )
    if weights_resolved.is_relative_to(experiment_dir) or experiment_dir == weights_dir:
        raise ValueError(
            f"Experiment output directory ({experiment_dir}) collides with baseline checkpoint "
            f"path ({weights_resolved})."
        )
    if experiment_dir.exists():
        raise FileExistsError(
            f"Experiment output directory already exists and will not be overwritten: {experiment_dir}"
        )

    return experiment_dir


def check_cuda_and_gpu(device: str) -> dict[str, Any]:
    """Verify CUDA/GPU availability for GPU targets and report current VRAM metrics."""
    clean_device = device.strip()
    if not clean_device:
        raise ValueError("'device' must not be empty.")

    if clean_device.lower() == "cpu":
        return {
            "device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": None,
            "total_vram_mb": None,
            "free_vram_mb": None,
            "used_vram_mb": None,
        }

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA GPU device '{clean_device}' requested, but torch.cuda.is_available() is False. "
            "Check NVIDIA driver and PyTorch CUDA installation."
        )

    idx_str = clean_device.lower().removeprefix("cuda:").split(",")[0].strip()
    device_index = 0 if idx_str in {"", "cuda"} else int(idx_str)
    device_count = torch.cuda.device_count()
    if device_index < 0 or device_index >= device_count:
        raise RuntimeError(
            f"Requested CUDA device index {device_index} is out of range (available: {device_count})."
        )

    props = torch.cuda.get_device_properties(device_index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    return {
        "device": clean_device,
        "device_index": device_index,
        "cuda_available": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_mb": round(total_bytes / (1024.0 * 1024.0), 1),
        "free_vram_mb": round(free_bytes / (1024.0 * 1024.0), 1),
        "used_vram_mb": round((total_bytes - free_bytes) / (1024.0 * 1024.0), 1),
    }


def _default_trainer_factory(weights_path: Path) -> Any:
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def format_config_summary(
    *,
    config: TrainingConfig,
    weights_path: Path,
    weights_sha256: str,
    dataset_yaml_path: Path,
    split_paths: dict[str, Any],
    manifest_stats: dict[str, Any] | None,
    experiment_dir: Path,
    gpu_info: dict[str, Any],
    dry_run: bool,
) -> str:
    """Build human-readable pre-flight configuration and safety summary."""
    train_target = str(split_paths["train_path"])
    if manifest_stats is not None:
        train_target = (
            f"{manifest_stats['manifest_path']} "
            f"(entries={manifest_stats['total_entries']}, "
            f"unique={manifest_stats['unique_entries']}, "
            f"oversampled_duplicates={manifest_stats['duplicate_entries']})"
        )
    lines = [
        "=== RoadGuard Fine-Tuning Pre-Flight Summary ===",
        f"Mode            : {'DRY-RUN (no training, no writes)' if dry_run else 'TRAINING'}",
        f"Checkpoint      : {weights_path}",
        f"Checkpoint SHA  : {weights_sha256} (VERIFIED)",
        f"Dataset YAML    : {dataset_yaml_path}",
        f"Dataset Root    : {split_paths['dataset_root']} (resolved absolute)",
        f"Train Split     : {config.train_split} -> {train_target}",
        f"Val Split       : {config.val_split} -> {split_paths['val_path']}",
        "Internal Test   : ISOLATED (never written to resolved training YAML)",
        f"Experiment Dir  : {experiment_dir}",
        (
            f"Device / GPU    : {gpu_info['device']} | {gpu_info.get('gpu_name') or 'CPU'} | "
            f"Free VRAM: {gpu_info.get('free_vram_mb')} MB / Total: {gpu_info.get('total_vram_mb')} MB | "
            f"PyTorch {gpu_info['torch_version']} (CUDA {gpu_info['cuda_version']})"
        ),
        (
            f"Hyperparameters : imgsz={config.imgsz}, batch={config.batch}, workers={config.workers}, "
            f"cache={config.cache}, amp={config.amp}, optimizer={config.optimizer}, "
            f"lr0={config.lr0}, lrf={config.lrf}, cos_lr={config.cos_lr}, "
            f"weight_decay={config.weight_decay}, warmup_epochs={config.warmup_epochs}"
        ),
        (
            f"Schedule & Aug  : epochs={config.epochs}, patience={config.patience}, "
            f"mosaic={config.mosaic}, mixup={config.mixup}, close_mosaic={config.close_mosaic}, "
            f"freeze={config.freeze}, seed={config.seed}, deterministic={config.deterministic}"
        ),
    ]
    return "\n".join(lines)


def _setup_file_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"roadguard.train.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


def build_experiment_metadata(
    *,
    config: TrainingConfig,
    config_path: Path,
    experiment_name: str,
    experiment_dir: Path,
    weights_path: Path,
    weights_sha256: str,
    dataset_yaml_path: Path,
    resolved_dataset_yaml_path: str | None,
    split_paths: dict[str, Any],
    manifest_stats: dict[str, Any] | None,
    gpu_info: dict[str, Any],
    status: str,
    started_at_utc: str,
    finished_at_utc: str | None = None,
    trained_weights_path: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Construct reproducible experiment metadata payload."""
    serialized_manifest_stats = (
        {
            "manifest_path": str(manifest_stats["manifest_path"]),
            "total_entries": manifest_stats["total_entries"],
            "unique_entries": manifest_stats["unique_entries"],
            "duplicate_entries": manifest_stats["duplicate_entries"],
        }
        if manifest_stats is not None
        else None
    )
    return {
        "experiment_name": experiment_name,
        "status": status,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "config_path": str(config_path),
        "experiment_dir": str(experiment_dir),
        "baseline_checkpoint": str(weights_path),
        "baseline_sha256": weights_sha256,
        "dataset_yaml": str(dataset_yaml_path),
        "resolved_dataset_yaml": resolved_dataset_yaml_path,
        "train_split": config.train_split,
        "val_split": config.val_split,
        "train_path": str(split_paths["train_path"]),
        "val_path": str(split_paths["val_path"]),
        "train_manifest_stats": serialized_manifest_stats,
        "gpu": gpu_info,
        "hyperparameters": asdict(config),
        "trained_weights_path": trained_weights_path,
        "error": error,
    }


def write_experiment_metadata(experiment_dir: Path, metadata: dict[str, Any]) -> Path:
    """Persist experiment metadata JSON inside the isolated experiment directory."""
    meta_path = experiment_dir / "experiment_metadata.json"
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta_path


def execute_training(
    config_path: Path,
    experiment_name: str,
    *,
    dry_run: bool = False,
    trainer_factory: Callable[[Path], Any] | None = None,
    gpu_inspector: Callable[[str], dict[str, Any]] | None = None,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Validate config/paths/checkpoint/GPU and run either dry-run or isolated training."""
    resolved_config_path = config_path.resolve()
    config = load_training_config(resolved_config_path)

    weights_path = resolve_repo_path(config.model_checkpoint)
    actual_sha256 = verify_checkpoint_integrity(
        weights_path, config.expected_checkpoint_sha256
    )

    dataset_yaml_path = resolve_repo_path(config.dataset_yaml)
    split_paths = validate_dataset_and_splits(
        dataset_yaml_path,
        train_split=config.train_split,
        val_split=config.val_split,
    )
    train_manifest_path = (
        resolve_repo_path(config.train_manifest)
        if config.train_manifest is not None
        else None
    )
    manifest_stats = (
        validate_train_manifest(
            train_manifest_path,
            expected_train_dir=split_paths["train_path"],
            dataset_root=split_paths["dataset_root"],
        )
        if train_manifest_path is not None
        else None
    )

    project_dir = resolve_repo_path(config.project_dir)
    experiment_dir = validate_output_paths(weights_path, project_dir, experiment_name)

    inspector = gpu_inspector or check_cuda_and_gpu
    gpu_info = inspector(config.device)

    summary = format_config_summary(
        config=config,
        weights_path=weights_path,
        weights_sha256=actual_sha256,
        dataset_yaml_path=dataset_yaml_path,
        split_paths=split_paths,
        manifest_stats=manifest_stats,
        experiment_dir=experiment_dir,
        gpu_info=gpu_info,
        dry_run=dry_run,
    )
    output_fn(summary)

    if dry_run:
        output_fn(
            "[DRY-RUN] All validations passed. Training was NOT started and no files were created."
        )
        return {
            "status": "dry_run_ok",
            "experiment_name": experiment_name.strip(),
            "experiment_dir": str(experiment_dir),
            "baseline_sha256": actual_sha256,
            "gpu": gpu_info,
            "train_manifest_stats": (
                {
                    "manifest_path": str(manifest_stats["manifest_path"]),
                    "total_entries": manifest_stats["total_entries"],
                    "unique_entries": manifest_stats["unique_entries"],
                    "duplicate_entries": manifest_stats["duplicate_entries"],
                }
                if manifest_stats is not None
                else None
            ),
            "hyperparameters": asdict(config),
        }

    started_at = datetime.now(UTC).isoformat()
    experiment_dir.mkdir(parents=True, exist_ok=False)
    resolved_ds_yaml, _ = write_resolved_dataset_yaml(
        dataset_yaml_path,
        experiment_dir / "resolved_dataset.yaml",
        train_split=config.train_split,
        val_split=config.val_split,
        train_manifest_path=train_manifest_path,
    )
    (experiment_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    logger = _setup_file_logger(experiment_dir / "training.log")
    logger.info(
        "Starting RoadGuard fine-tuning experiment '%s'", experiment_name.strip()
    )
    logger.info("Resolved Ultralytics dataset YAML: %s", resolved_ds_yaml)
    logger.info("\n%s", summary)

    metadata = build_experiment_metadata(
        config=config,
        config_path=resolved_config_path,
        experiment_name=experiment_name.strip(),
        experiment_dir=experiment_dir,
        weights_path=weights_path,
        weights_sha256=actual_sha256,
        dataset_yaml_path=dataset_yaml_path,
        resolved_dataset_yaml_path=str(resolved_ds_yaml),
        split_paths=split_paths,
        manifest_stats=manifest_stats,
        gpu_info=gpu_info,
        status="running",
        started_at_utc=started_at,
    )
    write_experiment_metadata(experiment_dir, metadata)

    factory = trainer_factory or _default_trainer_factory
    try:
        model = factory(weights_path)
        # validate_output_paths + mkdir(exist_ok=False) guarantee experiment_dir is brand-new;
        # pass exist_ok=True to Ultralytics so it writes weights directly into experiment_dir
        # instead of incrementing to `<experiment>2`. Pass resolved_ds_yaml (never raw data.yaml).
        model.train(
            data=str(resolved_ds_yaml),
            imgsz=config.imgsz,
            batch=config.batch,
            workers=config.workers,
            cache=config.cache,
            device=config.device,
            amp=config.amp,
            optimizer=config.optimizer,
            lr0=config.lr0,
            lrf=config.lrf,
            cos_lr=config.cos_lr,
            weight_decay=config.weight_decay,
            warmup_epochs=config.warmup_epochs,
            epochs=config.epochs,
            patience=config.patience,
            mosaic=config.mosaic,
            mixup=config.mixup,
            close_mosaic=config.close_mosaic,
            freeze=config.freeze,
            seed=config.seed,
            deterministic=config.deterministic,
            project=str(project_dir),
            name=experiment_name.strip(),
            exist_ok=True,
        )
        verify_checkpoint_integrity(weights_path, actual_sha256)
        best_candidate = experiment_dir / "weights" / "best.pt"
        last_candidate = experiment_dir / "weights" / "last.pt"
        trained_path = (
            str(best_candidate)
            if best_candidate.is_file()
            else (str(last_candidate) if last_candidate.is_file() else None)
        )
        metadata["status"] = "completed"
        metadata["finished_at_utc"] = datetime.now(UTC).isoformat()
        metadata["trained_weights_path"] = trained_path
        meta_path = write_experiment_metadata(experiment_dir, metadata)
        logger.info(
            "Experiment '%s' completed. Metadata: %s",
            experiment_name.strip(),
            meta_path,
        )
        return metadata
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["finished_at_utc"] = datetime.now(UTC).isoformat()
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        write_experiment_metadata(experiment_dir, metadata)
        logger.exception("Experiment '%s' failed", experiment_name.strip())
        raise RuntimeError(
            f"Training experiment '{experiment_name.strip()}' failed: {exc}"
        ) from exc
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for RoadGuard training runner."""
    parser = argparse.ArgumentParser(
        description="RoadGuard controlled YOLOv8 fine-tuning runner with strict safety checks."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to training YAML config (e.g. scripts/training/configs/rdd2022_yolov8s.yaml).",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        help="Unique experiment folder name (e.g. E1_baseline_finetune).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, SHA256, dataset splits, and GPU without starting training.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    try:
        execute_training(args.config, args.experiment, dry_run=args.dry_run)
        return 0
    except (
        ValueError,
        TypeError,
        FileNotFoundError,
        FileExistsError,
        KeyError,
        RuntimeError,
        OSError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
