"""Live GPS fixes from the phone for in-vehicle camera sessions.

Revision ID: 0007_gps_fixes
Revises: 0006_work_orders
Create Date: 2026-12-06 18:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_gps_fixes"
down_revision: str | Sequence[str] | None = "0006_work_orders"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "gps_fixes",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("accuracy_m", sa.Float(), nullable=True),
        sa.Column("speed_mps", sa.Float(), nullable=True),
        sa.CheckConstraint("latitude BETWEEN -90 AND 90", name="ck_gps_fixes_latitude"),
        sa.CheckConstraint("longitude BETWEEN -180 AND 180", name="ck_gps_fixes_longitude"),
        sa.PrimaryKeyConstraint("id", name="pk_gps_fixes"),
    )
    op.create_index("ix_gps_fixes_recorded_at", "gps_fixes", ["recorded_at"])


def downgrade() -> None:
    op.drop_index("ix_gps_fixes_recorded_at", table_name="gps_fixes")
    op.drop_table("gps_fixes")
