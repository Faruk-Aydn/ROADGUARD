"""Store an optional GPX-derived track per video session and allow GPX as location source.

Revision ID: 0005_session_gps_track
Revises: 0004_pause_requested
Create Date: 2026-12-02 22:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_session_gps_track"
down_revision: str | Sequence[str] | None = "0004_pause_requested"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD = (
    "(latitude IS NULL AND longitude IS NULL AND location_source IS NULL) OR "
    "(latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 "
    "AND location_source IN ('MANUAL', 'EXIF'))"
)
_NEW = (
    "(latitude IS NULL AND longitude IS NULL AND location_source IS NULL) OR "
    "(latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 "
    "AND location_source IN ('MANUAL', 'EXIF', 'GPX'))"
)


def upgrade() -> None:
    op.add_column(
        "analysis_sessions",
        sa.Column("gps_track", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.drop_constraint("ck_analysis_sessions_location_pair", "analysis_sessions", type_="check")
    op.create_check_constraint("ck_analysis_sessions_location_pair", "analysis_sessions", _NEW)


def downgrade() -> None:
    op.execute(
        "UPDATE analysis_sessions SET latitude = NULL, longitude = NULL, location_source = NULL "
        "WHERE location_source = 'GPX'"
    )
    op.drop_constraint("ck_analysis_sessions_location_pair", "analysis_sessions", type_="check")
    op.create_check_constraint("ck_analysis_sessions_location_pair", "analysis_sessions", _OLD)
    op.drop_column("analysis_sessions", "gps_track")
