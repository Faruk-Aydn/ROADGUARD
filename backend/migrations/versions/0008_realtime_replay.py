"""Add realtime_replay flag: a recorded video played back at its own speed like a live camera.

Revision ID: 0008_realtime_replay
Revises: 0007_gps_fixes
Create Date: 2026-12-23 11:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_realtime_replay"
down_revision: str | Sequence[str] | None = "0007_gps_fixes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "analysis_sessions",
        sa.Column("realtime_replay", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("analysis_sessions", "realtime_replay")
