"""Inspect production YOLO weights, architecture, class mapping, and runtime config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from roadguard_vision.config import (
    ModelClassMismatchError,
    PipelineConfig,
    compute_file_sha256,
    load_model_classes_config,
    resolve_device,
    validate_model_names,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "rdd2022-yolov8s.pt"
DEFAULT_CLASSES_CONFIG = REPO_ROOT / "vision" / "configs" / "model_classes.yaml"


@dataclass(frozen=True, slots=True)
class ModelInspectionReport:
    """Verified structural, training-origin, and runtime configuration metadata."""

    weights_path: str
    weights_exists: bool
    file_size_mb: float | None
    sha256: str | None
    model_source_id: str
    architecture: str | None
    parameter_count: int | None
    layer_count: int | None
    class_names: dict[int, str]
    classes_match_config: bool
    checkpoint_license: str | None
    checkpoint_date: str | None
    ultralytics_version: str | None
    train_args_summary: dict[str, Any]
    train_metrics: dict[str, Any]
    runtime_config: dict[str, Any]
    resolved_runtime_device: str
    commercial_license_notes: str


def inspect_model(
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    classes_config_path: Path | str = DEFAULT_CLASSES_CONFIG,
) -> ModelInspectionReport:
    """Inspect YOLO checkpoint weights and cross-verify against model_classes.yaml."""
    resolved_weights = Path(weights_path)
    resolved_cfg_path = Path(classes_config_path)

    classes_cfg = load_model_classes_config(resolved_cfg_path)
    pipeline_cfg = PipelineConfig()
    resolved_device = resolve_device(pipeline_cfg.device)

    if not resolved_weights.is_file():
        return ModelInspectionReport(
            weights_path=str(resolved_weights),
            weights_exists=False,
            file_size_mb=None,
            sha256=None,
            model_source_id=classes_cfg.model_id,
            architecture=None,
            parameter_count=None,
            layer_count=None,
            class_names={
                i: name for i, name in enumerate(classes_cfg.expected_classes)
            },
            classes_match_config=False,
            checkpoint_license=None,
            checkpoint_date=None,
            ultralytics_version=None,
            train_args_summary={},
            train_metrics={},
            runtime_config=pipeline_cfg.model_dump(),
            resolved_runtime_device=resolved_device,
            commercial_license_notes=(
                "Ultralytics YOLOv8 ve dronefreak/rdd2022-yolov8s AGPL-3.0 lisanslıdır; "
                "kapalı kaynak ticari dağıtım veya SaaS için hukuki doğrulama / Enterprise lisans "
                "gerekir."
            ),
        )

    file_size_mb = round(resolved_weights.stat().st_size / (1024 * 1024), 2)
    sha256 = compute_file_sha256(resolved_weights)

    ckpt = torch.load(str(resolved_weights), map_location="cpu", weights_only=False)
    model_obj = ckpt.get("model") if isinstance(ckpt, dict) else None

    raw_names = getattr(model_obj, "names", None)
    class_names: dict[int, str] = {}
    classes_match = False
    if isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
        try:
            validate_model_names(classes_cfg, class_names)
            classes_match = True
        except ModelClassMismatchError:
            classes_match = False

    param_count = (
        int(sum(p.numel() for p in model_obj.parameters()))
        if model_obj is not None
        else None
    )
    layers_seq = getattr(model_obj, "model", None)
    layer_count = len(layers_seq) if layers_seq is not None else None
    arch_name = type(model_obj).__name__ if model_obj is not None else None

    raw_train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
    interesting_keys = (
        "task",
        "model",
        "data",
        "epochs",
        "batch",
        "imgsz",
        "optimizer",
        "lr0",
        "iou",
        "mosaic",
        "fliplr",
    )
    train_args_summary = (
        {k: raw_train_args[k] for k in interesting_keys if k in raw_train_args}
        if isinstance(raw_train_args, dict)
        else {}
    )

    raw_train_metrics = ckpt.get("train_metrics") if isinstance(ckpt, dict) else None
    train_metrics = (
        {str(k): v for k, v in raw_train_metrics.items()}
        if isinstance(raw_train_metrics, dict)
        else {}
    )

    return ModelInspectionReport(
        weights_path=str(resolved_weights),
        weights_exists=True,
        file_size_mb=file_size_mb,
        sha256=sha256,
        model_source_id=classes_cfg.model_id,
        architecture=arch_name,
        parameter_count=param_count,
        layer_count=layer_count,
        class_names=class_names,
        classes_match_config=classes_match,
        checkpoint_license=str(ckpt.get("license")) if isinstance(ckpt, dict) else None,
        checkpoint_date=str(ckpt.get("date")) if isinstance(ckpt, dict) else None,
        ultralytics_version=str(ckpt.get("version"))
        if isinstance(ckpt, dict)
        else None,
        train_args_summary=train_args_summary,
        train_metrics=train_metrics,
        runtime_config=pipeline_cfg.model_dump(),
        resolved_runtime_device=resolved_device,
        commercial_license_notes=(
            "Ultralytics ve dronefreak/rdd2022-yolov8s AGPL-3.0 lisanslıdır (ticari/SaaS "
            "dağıtımda kaynak paylaşım yükümlülüğü veya Enterprise lisans gereksinimi "
            "doğrulanmalıdır; docs/licenses.md)."
        ),
    )
