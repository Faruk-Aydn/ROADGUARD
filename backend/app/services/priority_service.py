"""Explainable priority decision-support scoring loaded strictly from config/priority.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.models.enums import DamageType, PriorityLevel


class PriorityConfigError(ValueError):
    """Raised when priority.yaml is missing, unreadable, or fails schema validation."""


class _WeightsSchema(BaseModel):
    severity: float = Field(gt=0.0, le=1.0)
    size: float = Field(gt=0.0, le=1.0)
    recurrence: float = Field(ge=0.0, le=1.0)
    location: float = Field(ge=0.0, le=1.0)


class _SizeSchema(BaseModel):
    area_ratio_cap: float = Field(gt=0.0, le=1.0)


class _RecurrenceSchema(BaseModel):
    radius_m: float = Field(gt=0.0)
    window_days: int = Field(ge=1)
    count_cap: int = Field(ge=1)


class _LevelsSchema(BaseModel):
    CRITICAL: float = Field(ge=0.0, le=100.0)
    HIGH: float = Field(ge=0.0, le=100.0)
    MEDIUM: float = Field(ge=0.0, le=100.0)
    LOW: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_descending(self) -> _LevelsSchema:
        if not (self.CRITICAL > self.HIGH > self.MEDIUM >= self.LOW):
            raise ValueError(
                "Priority level thresholds must satisfy CRITICAL > HIGH > MEDIUM >= LOW."
            )
        return self


class PriorityConfigSchema(BaseModel):
    """Strict Pydantic schema matching config/priority.yaml."""

    version: int = Field(ge=1)
    weights: _WeightsSchema
    severity_by_class: dict[str, float]
    size: _SizeSchema
    recurrence: _RecurrenceSchema
    levels: _LevelsSchema

    @model_validator(mode="after")
    def validate_severities(self) -> PriorityConfigSchema:
        if not self.severity_by_class:
            raise ValueError("severity_by_class cannot be empty.")
        for name, val in self.severity_by_class.items():
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"Severity for '{name}' must be within [0.0, 1.0], got {val}.")
        return self


@dataclass(frozen=True, slots=True)
class PriorityResult:
    """Computed priority decision-support score, level, and transparent breakdown."""

    score: float
    level: PriorityLevel
    breakdown: dict[str, Any]


class PriorityService:
    """Computes deterministic, explainable maintenance priority scores from priority.yaml."""

    def __init__(self, config: PriorityConfigSchema, *, config_path: Path | None = None) -> None:
        self._config = config
        self._config_path = config_path

    @classmethod
    def from_yaml(cls, path: Path | str) -> PriorityService:
        """Load and strictly validate priority rules from a YAML file on disk."""
        resolved = Path(path)
        if not resolved.is_file():
            raise PriorityConfigError(f"Öncelik yapılandırma dosyası bulunamadı: {resolved}")

        try:
            raw_text = resolved.read_text(encoding="utf-8")
            raw_data = yaml.safe_load(raw_text)
        except (OSError, yaml.YAMLError) as exc:
            raise PriorityConfigError(
                f"Öncelik yapılandırma dosyası okunamadı veya YAML sözdizimi bozuk: {resolved}"
            ) from exc

        if not isinstance(raw_data, dict):
            raise PriorityConfigError(
                f"Öncelik yapılandırması geçerli bir YAML sözlüğü olmalıdır: {resolved}"
            )

        try:
            validated = PriorityConfigSchema.model_validate(raw_data)
        except (ValidationError, ValueError) as exc:
            raise PriorityConfigError(
                f"Öncelik yapılandırma şeması geçersiz: {exc}"
            ) from exc

        return cls(validated, config_path=resolved)

    @property
    def config(self) -> PriorityConfigSchema:
        return self._config

    def _resolve_severity(self, raw_class_name: str, damage_type: DamageType | str) -> float:
        normalized_class = raw_class_name.strip().lower()
        if normalized_class in self._config.severity_by_class:
            return float(self._config.severity_by_class[normalized_class])

        # Fall back to canonical damage type if a configured alias exists, never invent numbers.
        normalized_type = str(damage_type).strip().lower()
        if normalized_type in self._config.severity_by_class:
            return float(self._config.severity_by_class[normalized_type])

        raise ValueError(
            f"Tanımlanmamış hasar sınıfı için şiddet ağırlığı bulunamadı: {raw_class_name!r}"
        )

    def _classify_level(self, score: float) -> PriorityLevel:
        levels = self._config.levels
        if score >= levels.CRITICAL:
            return PriorityLevel.CRITICAL
        if score >= levels.HIGH:
            return PriorityLevel.HIGH
        if score >= levels.MEDIUM:
            return PriorityLevel.MEDIUM
        return PriorityLevel.LOW

    def calculate(
        self,
        *,
        raw_class_name: str,
        damage_type: DamageType | str,
        confidence: float,
        bbox_width: int,
        bbox_height: int,
        frame_width: int,
        frame_height: int,
        recurrence_count: int | None = None,
        location_score: float | None = None,
    ) -> PriorityResult:
        """Calculate normalized [0, 100] priority decision-support score and breakdown."""
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(f"confidence must be within [0.0, 1.0], got {confidence}")
        if bbox_width <= 0 or bbox_height <= 0:
            raise ValueError("bbox_width and bbox_height must be positive.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")
        if recurrence_count is not None and recurrence_count < 0:
            raise ValueError("recurrence_count cannot be negative.")
        if location_score is not None and not (0.0 <= location_score <= 1.0):
            raise ValueError("location_score must be within [0.0, 1.0].")

        severity_val = self._resolve_severity(raw_class_name, damage_type)

        frame_area = frame_width * frame_height
        bbox_area = bbox_width * bbox_height
        area_ratio = min(1.0, bbox_area / frame_area)
        size_val = min(1.0, area_ratio / self._config.size.area_ratio_cap)

        active_components: dict[str, tuple[float, float]] = {
            "severity": (severity_val, float(self._config.weights.severity)),
            "size": (size_val, float(self._config.weights.size)),
        }
        missing_components: list[str] = []

        if recurrence_count is not None and self._config.weights.recurrence > 0:
            rec_val = min(1.0, recurrence_count / self._config.recurrence.count_cap)
            active_components["recurrence"] = (rec_val, float(self._config.weights.recurrence))
        else:
            missing_components.append("recurrence")

        if location_score is not None and self._config.weights.location > 0:
            active_components["location"] = (
                float(location_score),
                float(self._config.weights.location),
            )
        else:
            missing_components.append("location")

        weight_sum = sum(weight for _val, weight in active_components.values())
        if weight_sum <= 0.0:
            raise PriorityConfigError(
                "Etkin bileşen ağırlıklarının toplamı sıfırdan büyük olmalıdır."
            )

        weighted_sum = 0.0
        components_breakdown: dict[str, dict[str, float]] = {}
        for name, (comp_value, raw_weight) in active_components.items():
            normalized_weight = raw_weight / weight_sum
            contribution = comp_value * normalized_weight * 100.0
            weighted_sum += contribution
            components_breakdown[name] = {
                "value": round(comp_value, 6),
                "raw_weight": round(raw_weight, 6),
                "normalized_weight": round(normalized_weight, 6),
                "contribution": round(contribution, 4),
            }

        clamped_score = round(max(0.0, min(100.0, weighted_sum)), 2)
        level = self._classify_level(clamped_score)

        breakdown: dict[str, Any] = {
            "config_version": self._config.version,
            "decision_support_disclaimer": (
                "Açıklanabilir karar destek skorudur; mühendislik değerlendirmesi yerine geçmez."
            ),
            "raw_class_name": raw_class_name,
            "confidence_observed": round(float(confidence), 6),
            "confidence_excluded": True,
            "area_ratio": round(area_ratio, 6),
            "components": components_breakdown,
            "missing_components": missing_components,
            "score": clamped_score,
            "level": level.value,
        }
        return PriorityResult(score=clamped_score, level=level, breakdown=breakdown)
