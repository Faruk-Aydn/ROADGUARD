"""Metadata tests for RoadGuard SQLAlchemy 2 ORM models."""

from sqlalchemy import CheckConstraint, UniqueConstraint

from app.models import Base

EXPECTED_TABLES = {
    "users",
    "model_versions",
    "analysis_sessions",
    "detections",
    "evidence",
    "detection_status_history",
    "maintenance_records",
    "app_settings",
    "system_errors",
    "gps_fixes",
}


def test_all_tables_registered_in_metadata() -> None:
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


def test_detections_unique_partial_index_and_check_constraints() -> None:
    detections = Base.metadata.tables["detections"]

    unique_cols = {
        tuple(c.columns.keys())
        for c in detections.constraints
        if isinstance(c, UniqueConstraint)
    }
    assert ("event_key",) in unique_cols

    index_names = {idx.name for idx in detections.indexes}
    assert "ix_detections_lat_lon" in index_names

    check_names = {
        c.name for c in detections.constraints if isinstance(c, CheckConstraint)
    }
    assert "ck_detections_confidence_range" in check_names
    assert "ck_detections_priority_score_range" in check_names
    assert "ck_detections_bbox_dimensions_positive" in check_names


def test_evidence_has_unique_detection_fk() -> None:
    evidence = Base.metadata.tables["evidence"]
    unique_cols = {
        tuple(c.columns.keys())
        for c in evidence.constraints
        if isinstance(c, UniqueConstraint)
    }
    assert ("detection_id",) in unique_cols


def test_status_history_composite_index_present() -> None:
    history = Base.metadata.tables["detection_status_history"]
    index_names = {idx.name for idx in history.indexes}
    assert "ix_detection_status_history_detection_changed" in index_names
