"""Add service bulletins and NHTSA investigations.

Revision ID: 0004
Revises: 0003
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _synced_at() -> sa.Column:
    return sa.Column(
        "synced_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
    )


def _vehicle_table(name: str, key: str, parent: str) -> None:
    op.create_table(
        name,
        sa.Column(
            key, sa.Text(), sa.ForeignKey(f"{parent}.{key}", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("make", sa.Text(), primary_key=True),
        sa.Column("model", sa.Text(), primary_key=True),
        sa.Column("model_year", sa.SmallInteger(), primary_key=True, autoincrement=False),
    )
    op.create_index(f"idx_{name}_lookup", name, ["make", "model", "model_year"])


def upgrade() -> None:
    op.create_table(
        "bulletins",
        sa.Column("nhtsa_id", sa.Text(), primary_key=True),
        sa.Column("document_id", sa.Text(), nullable=False),
        sa.Column("communication_type", sa.Text(), nullable=False),
        sa.Column("communication_date", sa.Date()),
        sa.Column("added_date", sa.Date()),
        sa.Column("campaign_id", sa.Text()),
        sa.Column("components", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        _synced_at(),
    )
    _vehicle_table("bulletin_vehicles", "nhtsa_id", "bulletins")
    op.create_table(
        "investigations",
        sa.Column("action_number", sa.Text(), primary_key=True),
        sa.Column("manufacturer", sa.Text(), nullable=False),
        sa.Column("opened_date", sa.Date()),
        sa.Column("closed_date", sa.Date()),
        sa.Column("campaign_numbers", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("components", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        _synced_at(),
    )
    _vehicle_table("investigation_vehicles", "action_number", "investigations")
    op.drop_constraint("ck_sync_runs_source_type", "sync_runs", type_="check")
    op.create_check_constraint(
        "ck_sync_runs_source_type",
        "sync_runs",
        "source_type IN ('complaint', 'recall', 'bulletin', 'investigation')",
    )


def downgrade() -> None:
    op.execute("DELETE FROM sync_runs WHERE source_type IN ('bulletin', 'investigation')")
    op.drop_constraint("ck_sync_runs_source_type", "sync_runs", type_="check")
    op.create_check_constraint(
        "ck_sync_runs_source_type", "sync_runs", "source_type IN ('complaint', 'recall')"
    )
    for name in ("investigation_vehicles", "investigations", "bulletin_vehicles", "bulletins"):
        op.drop_table(name)
