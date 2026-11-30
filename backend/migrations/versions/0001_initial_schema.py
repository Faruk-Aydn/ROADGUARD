"""Initial PostgreSQL schema for RoadGuard (9 tables).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-30 19:50:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("role IN ('ADMIN', 'OPERATOR')", name="ck_users_role_valid"),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "model_versions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("weights_path", sa.String(length=500), nullable=False),
        sa.Column("classes", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_versions"),
    )

    op.create_table(
        "system_errors",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("component", sa.String(length=64), nullable=False),
        sa.Column("level", sa.String(length=16), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_system_errors"),
    )
    op.create_index("ix_system_errors_component", "system_errors", ["component"], unique=False)
    op.create_index("ix_system_errors_created_at", "system_errors", ["created_at"], unique=False)

    op.create_table(
        "app_settings",
        sa.Column("key", sa.String(length=120), nullable=False),
        sa.Column("value", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("updated_by", sa.BigInteger(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["updated_by"],
            ["users.id"],
            name="fk_app_settings_updated_by_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("key", name="pk_app_settings"),
    )

    op.create_table(
        "analysis_sessions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_name", sa.String(length=255), nullable=False),
        sa.Column("model_version_id", sa.BigInteger(), nullable=True),
        sa.Column("confidence_threshold", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("frames_processed", sa.Integer(), nullable=False),
        sa.Column("avg_fps", sa.Float(), nullable=True),
        sa.Column("avg_latency_ms", sa.Float(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_by", sa.BigInteger(), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "source_type IN ('CAMERA', 'VIDEO', 'DEMO')",
            name="ck_analysis_sessions_source_type_valid",
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED')",
            name="ck_analysis_sessions_status_valid",
        ),
        sa.CheckConstraint(
            "confidence_threshold > 0.0 AND confidence_threshold <= 1.0",
            name="ck_analysis_sessions_confidence_threshold_range",
        ),
        sa.CheckConstraint(
            "frames_processed >= 0",
            name="ck_analysis_sessions_frames_processed_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_analysis_sessions_model_version_id_model_versions",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["started_by"],
            ["users.id"],
            name="fk_analysis_sessions_started_by_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_analysis_sessions"),
    )
    op.create_index(
        "ix_analysis_sessions_source_type",
        "analysis_sessions",
        ["source_type"],
        unique=False,
    )
    op.create_index("ix_analysis_sessions_status", "analysis_sessions", ["status"], unique=False)

    op.create_table(
        "detections",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("event_key", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.BigInteger(), nullable=True),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("damage_type", sa.String(length=32), nullable=False),
        sa.Column("raw_class_name", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("priority_score", sa.Float(), nullable=False),
        sa.Column("priority_level", sa.String(length=32), nullable=False),
        sa.Column("priority_breakdown", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("bbox_x", sa.Integer(), nullable=False),
        sa.Column("bbox_y", sa.Integer(), nullable=False),
        sa.Column("bbox_width", sa.Integer(), nullable=False),
        sa.Column("bbox_height", sa.Integer(), nullable=False),
        sa.Column("frame_width", sa.Integer(), nullable=False),
        sa.Column("frame_height", sa.Integer(), nullable=False),
        sa.Column("video_position_ms", sa.Integer(), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("detected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_name", sa.String(length=255), nullable=False),
        sa.Column("model_version_id", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "damage_type IN ('POTHOLE', 'CRACK')",
            name="ck_detections_damage_type_valid",
        ),
        sa.CheckConstraint(
            "priority_level IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')",
            name="ck_detections_priority_level_valid",
        ),
        sa.CheckConstraint(
            "source_type IN ('CAMERA', 'VIDEO', 'DEMO')",
            name="ck_detections_source_type_valid",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="ck_detections_status_valid",
        ),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_detections_confidence_range",
        ),
        sa.CheckConstraint(
            "priority_score >= 0.0 AND priority_score <= 100.0",
            name="ck_detections_priority_score_range",
        ),
        sa.CheckConstraint(
            "bbox_width > 0 AND bbox_height > 0",
            name="ck_detections_bbox_dimensions_positive",
        ),
        sa.CheckConstraint(
            "frame_width > 0 AND frame_height > 0",
            name="ck_detections_frame_dimensions_positive",
        ),
        sa.CheckConstraint(
            "latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)",
            name="ck_detections_latitude_range",
        ),
        sa.CheckConstraint(
            "longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)",
            name="ck_detections_longitude_range",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_detections_model_version_id_model_versions",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["analysis_sessions.id"],
            name="fk_detections_session_id_analysis_sessions",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_detections"),
        sa.UniqueConstraint("event_key", name="uq_detections_event_key"),
    )
    op.create_index("ix_detections_damage_type", "detections", ["damage_type"], unique=False)
    op.create_index("ix_detections_detected_at", "detections", ["detected_at"], unique=False)
    op.create_index(
        "ix_detections_lat_lon",
        "detections",
        ["latitude", "longitude"],
        unique=False,
        postgresql_where=sa.text("latitude IS NOT NULL AND longitude IS NOT NULL"),
    )
    op.create_index(
        "ix_detections_priority_level",
        "detections",
        ["priority_level"],
        unique=False,
    )
    op.create_index("ix_detections_session_id", "detections", ["session_id"], unique=False)
    op.create_index("ix_detections_source_type", "detections", ["source_type"], unique=False)
    op.create_index("ix_detections_status", "detections", ["status"], unique=False)

    op.create_table(
        "evidence",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.BigInteger(), nullable=False),
        sa.Column("original_image_path", sa.String(length=500), nullable=False),
        sa.Column("annotated_image_path", sa.String(length=500), nullable=False),
        sa.Column("thumbnail_path", sa.String(length=500), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detections.id"],
            name="fk_evidence_detection_id_detections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evidence"),
        sa.UniqueConstraint("detection_id", name="uq_evidence_detection_id"),
    )

    op.create_table(
        "detection_status_history",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.BigInteger(), nullable=False),
        sa.Column("entry_type", sa.String(length=32), nullable=False),
        sa.Column("old_status", sa.String(length=32), nullable=True),
        sa.Column("new_status", sa.String(length=32), nullable=False),
        sa.Column("changed_by", sa.BigInteger(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "changed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "entry_type IN ('STATUS_CHANGE', 'REVIEW_NOTE')",
            name="ck_detection_status_history_entry_type_valid",
        ),
        sa.CheckConstraint(
            "old_status IS NULL OR old_status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="ck_detection_status_history_old_status_valid",
        ),
        sa.CheckConstraint(
            "new_status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="ck_detection_status_history_new_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["changed_by"],
            ["users.id"],
            name="fk_detection_status_history_changed_by_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detections.id"],
            name="fk_detection_status_history_detection_id_detections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_detection_status_history"),
    )
    op.create_index(
        "ix_detection_status_history_detection_changed",
        "detection_status_history",
        ["detection_id", "changed_at"],
        unique=False,
    )

    op.create_table(
        "maintenance_records",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("assigned_user_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'PLANNED', 'COMPLETED', 'INVALID')",
            name="ck_maintenance_records_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["assigned_user_id"],
            ["users.id"],
            name="fk_maintenance_records_assigned_user_id_users",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detections.id"],
            name="fk_maintenance_records_detection_id_detections",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_maintenance_records"),
    )
    op.create_index(
        "ix_maintenance_records_detection_id",
        "maintenance_records",
        ["detection_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_maintenance_records_detection_id", table_name="maintenance_records")
    op.drop_table("maintenance_records")

    op.drop_index(
        "ix_detection_status_history_detection_changed",
        table_name="detection_status_history",
    )
    op.drop_table("detection_status_history")

    op.drop_table("evidence")

    op.drop_index("ix_detections_status", table_name="detections")
    op.drop_index("ix_detections_source_type", table_name="detections")
    op.drop_index("ix_detections_session_id", table_name="detections")
    op.drop_index("ix_detections_priority_level", table_name="detections")
    op.drop_index(
        "ix_detections_lat_lon",
        table_name="detections",
        postgresql_where=sa.text("latitude IS NOT NULL AND longitude IS NOT NULL"),
    )
    op.drop_index("ix_detections_detected_at", table_name="detections")
    op.drop_index("ix_detections_damage_type", table_name="detections")
    op.drop_table("detections")

    op.drop_index("ix_analysis_sessions_status", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_source_type", table_name="analysis_sessions")
    op.drop_table("analysis_sessions")

    op.drop_table("app_settings")

    op.drop_index("ix_system_errors_created_at", table_name="system_errors")
    op.drop_index("ix_system_errors_component", table_name="system_errors")
    op.drop_table("system_errors")

    op.drop_table("model_versions")

    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
