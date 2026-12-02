"""Add optional session-level GPS location (manual entry or image EXIF).

Revision ID: 0003_session_location
Revises: 0002_analysis_queue_image
Create Date: 2026-12-02 19:30:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_session_location"
down_revision: str | Sequence[str] | None = "0002_analysis_queue_image"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("analysis_sessions", sa.Column("latitude", sa.Float(), nullable=True))
    op.add_column("analysis_sessions", sa.Column("longitude", sa.Float(), nullable=True))
    op.add_column(
        "analysis_sessions", sa.Column("location_source", sa.String(length=16), nullable=True)
    )
    op.create_check_constraint(
        "ck_analysis_sessions_location_pair",
        "analysis_sessions",
        "(latitude IS NULL AND longitude IS NULL AND location_source IS NULL) OR "
        "(latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 "
        "AND location_source IN ('MANUAL', 'EXIF'))",
    )


def downgrade() -> None:
    op.drop_constraint("ck_analysis_sessions_location_pair", "analysis_sessions", type_="check")
    op.drop_column("analysis_sessions", "location_source")
    op.drop_column("analysis_sessions", "longitude")
    op.drop_column("analysis_sessions", "latitude")
