"""Canonical domain enumerations shared across ORM models and schemas."""

from enum import StrEnum


class UserRole(StrEnum):
    ADMIN = "ADMIN"
    OPERATOR = "OPERATOR"


class SourceType(StrEnum):
    IMAGE = "IMAGE"
    CAMERA = "CAMERA"
    VIDEO = "VIDEO"
    DEMO = "DEMO"


class SessionStatus(StrEnum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DamageType(StrEnum):
    POTHOLE = "POTHOLE"
    CRACK = "CRACK"


class PriorityLevel(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DetectionStatus(StrEnum):
    PENDING = "PENDING"
    PLANNED = "PLANNED"
    COMPLETED = "COMPLETED"
    INVALID = "INVALID"


class StatusHistoryEntryType(StrEnum):
    STATUS_CHANGE = "STATUS_CHANGE"
    REVIEW_NOTE = "REVIEW_NOTE"
