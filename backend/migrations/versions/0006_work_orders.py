"""Turn maintenance_records into work orders: team, planned date, costs, completion.

One work order per detection (unique detection_id). The table was unused before this
revision, so the unique constraint cannot conflict with existing rows.

Revision ID: 0006_work_orders
Revises: 0005_session_gps_track
Create Date: 2026-12-06 12:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_work_orders"
down_revision: str | Sequence[str] | None = "0005_session_gps_track"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("maintenance_records", sa.Column("team", sa.String(length=120), nullable=True))
    op.add_column("maintenance_records", sa.Column("planned_date", sa.Date(), nullable=True))
    op.add_column(
        "maintenance_records", sa.Column("estimated_cost", sa.Numeric(12, 2), nullable=True)
    )
    op.add_column("maintenance_records", sa.Column("actual_cost", sa.Numeric(12, 2), nullable=True))
    op.add_column(
        "maintenance_records",
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("maintenance_records", sa.Column("created_by", sa.BigInteger(), nullable=True))
    op.create_foreign_key(
        "fk_maintenance_records_created_by_users",
        "maintenance_records",
        "users",
        ["created_by"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_unique_constraint(
        "uq_maintenance_records_detection_id", "maintenance_records", ["detection_id"]
    )
    op.create_check_constraint(
        "ck_maintenance_records_costs_non_negative",
        "maintenance_records",
        "(estimated_cost IS NULL OR estimated_cost >= 0) AND "
        "(actual_cost IS NULL OR actual_cost >= 0)",
    )
    op.create_index("ix_maintenance_records_planned_date", "maintenance_records", ["planned_date"])


def downgrade() -> None:
    op.drop_index("ix_maintenance_records_planned_date", table_name="maintenance_records")
    op.drop_constraint(
        "ck_maintenance_records_costs_non_negative", "maintenance_records", type_="check"
    )
    op.drop_constraint("uq_maintenance_records_detection_id", "maintenance_records", type_="unique")
    op.drop_constraint(
        "fk_maintenance_records_created_by_users", "maintenance_records", type_="foreignkey"
    )
    for column in (
        "created_by",
        "completed_at",
        "actual_cost",
        "estimated_cost",
        "planned_date",
        "team",
    ):
        op.drop_column("maintenance_records", column)
