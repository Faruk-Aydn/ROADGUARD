"""Add pause_requested flag for live camera/video sessions.

Revision ID: 0004_pause_requested
Revises: 0003_session_location
Create Date: 2026-12-02 20:30:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_pause_requested"
down_revision: str | Sequence[str] | None = "0003_session_location"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "analysis_sessions",
        sa.Column("pause_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("analysis_sessions", "pause_requested")
