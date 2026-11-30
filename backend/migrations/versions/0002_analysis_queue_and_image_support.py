"""Add PostgreSQL job queue fields, IMAGE source support, and nullable track_id.

Revision ID: 0002_analysis_queue_image
Revises: 0001_initial_schema
Create Date: 2026-11-30 21:45:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_analysis_queue_image"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Extend source_type and session status CHECK constraints while preserving existing values.
    op.drop_constraint(
        "ck_analysis_sessions_source_type_valid",
        "analysis_sessions",
        type_="check",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_source_type_valid",
        "analysis_sessions",
        "source_type IN ('IMAGE', 'CAMERA', 'VIDEO', 'DEMO')",
    )

    op.drop_constraint(
        "ck_analysis_sessions_status_valid",
        "analysis_sessions",
        type_="check",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_status_valid",
        "analysis_sessions",
        "status IN ("
        "'PENDING', 'QUEUED', 'PROCESSING', 'RUNNING', "
        "'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED', 'CANCELLED'"
        ")",
    )

    op.drop_constraint(
        "ck_detections_source_type_valid",
        "detections",
        type_="check",
    )
    op.create_check_constraint(
        "ck_detections_source_type_valid",
        "detections",
        "source_type IN ('IMAGE', 'CAMERA', 'VIDEO', 'DEMO')",
    )

    # 2. Allow NULL track_id for single-image detections without fabricating fake IDs.
    op.alter_column(
        "detections",
        "track_id",
        existing_type=sa.Integer(),
        nullable=True,
    )

    # 3. Add queue, upload metadata, cancellation, heartbeat, and retry fields to analysis_sessions.
    op.add_column(
        "analysis_sessions",
        sa.Column("input_file_path", sa.String(length=500), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column("input_sha256", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column("total_frames", sa.Integer(), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column(
            "cancel_requested",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column("locked_by", sa.String(length=120), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column(
            "max_attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("3"),
        ),
    )
    op.add_column(
        "analysis_sessions",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # Backfill created_at from started_at on existing historical sessions so ordering stays intact.
    op.execute(sa.text("UPDATE analysis_sessions SET created_at = started_at"))

    op.alter_column(
        "analysis_sessions",
        "started_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=True,
        server_default=None,
    )

    op.create_check_constraint(
        "ck_analysis_sessions_total_frames_non_negative",
        "analysis_sessions",
        "total_frames IS NULL OR total_frames >= 0",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_attempt_count_non_negative",
        "analysis_sessions",
        "attempt_count >= 0",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_max_attempts_positive",
        "analysis_sessions",
        "max_attempts >= 1",
    )

    op.create_index(
        "ix_analysis_sessions_input_sha256",
        "analysis_sessions",
        ["input_sha256"],
        unique=False,
    )
    op.create_index(
        "ix_analysis_sessions_queue_claim",
        "analysis_sessions",
        ["created_at"],
        unique=False,
        postgresql_where=sa.text("status = 'QUEUED'"),
    )
    op.create_index(
        "ix_analysis_sessions_started_by_created",
        "analysis_sessions",
        ["started_by", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_analysis_sessions_started_by_created", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_queue_claim", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_input_sha256", table_name="analysis_sessions")

    op.drop_constraint(
        "ck_analysis_sessions_max_attempts_positive",
        "analysis_sessions",
        type_="check",
    )
    op.drop_constraint(
        "ck_analysis_sessions_attempt_count_non_negative",
        "analysis_sessions",
        type_="check",
    )
    op.drop_constraint(
        "ck_analysis_sessions_total_frames_non_negative",
        "analysis_sessions",
        type_="check",
    )

    # Normalize rows created with A5 values before restoring 0001 NOT NULL / CHECK constraints.
    op.execute(
        sa.text(
            "UPDATE analysis_sessions "
            "SET started_at = COALESCE(started_at, created_at, now()) "
            "WHERE started_at IS NULL"
        )
    )
    op.alter_column(
        "analysis_sessions",
        "started_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.text("now()"),
    )

    op.drop_column("analysis_sessions", "created_at")
    op.drop_column("analysis_sessions", "max_attempts")
    op.drop_column("analysis_sessions", "attempt_count")
    op.drop_column("analysis_sessions", "heartbeat_at")
    op.drop_column("analysis_sessions", "locked_at")
    op.drop_column("analysis_sessions", "locked_by")
    op.drop_column("analysis_sessions", "cancel_requested")
    op.drop_column("analysis_sessions", "total_frames")
    op.drop_column("analysis_sessions", "input_sha256")
    op.drop_column("analysis_sessions", "input_file_path")

    op.execute(sa.text("UPDATE detections SET track_id = -1 WHERE track_id IS NULL"))
    op.alter_column(
        "detections",
        "track_id",
        existing_type=sa.Integer(),
        nullable=False,
    )

    op.execute(
        sa.text("UPDATE detections SET source_type = 'VIDEO' WHERE source_type = 'IMAGE'")
    )
    op.drop_constraint(
        "ck_detections_source_type_valid",
        "detections",
        type_="check",
    )
    op.create_check_constraint(
        "ck_detections_source_type_valid",
        "detections",
        "source_type IN ('CAMERA', 'VIDEO', 'DEMO')",
    )

    op.execute(
        sa.text(
            "UPDATE analysis_sessions SET status = 'RUNNING' WHERE status = 'PROCESSING'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE analysis_sessions SET status = 'STOPPED' "
            "WHERE status IN ('PENDING', 'QUEUED', 'CANCELLED')"
        )
    )
    op.drop_constraint(
        "ck_analysis_sessions_status_valid",
        "analysis_sessions",
        type_="check",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_status_valid",
        "analysis_sessions",
        "status IN ('RUNNING', 'PAUSED', 'STOPPED', 'COMPLETED', 'FAILED')",
    )

    op.execute(
        sa.text("UPDATE analysis_sessions SET source_type = 'VIDEO' WHERE source_type = 'IMAGE'")
    )
    op.drop_constraint(
        "ck_analysis_sessions_source_type_valid",
        "analysis_sessions",
        type_="check",
    )
    op.create_check_constraint(
        "ck_analysis_sessions_source_type_valid",
        "analysis_sessions",
        "source_type IN ('CAMERA', 'VIDEO', 'DEMO')",
    )
