"""Initial Step 1 loader schema.

Revision ID: 0001
Revises:
Create Date: 2026-12-25
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "complaints",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("source_type", sa.Text(), server_default="complaint", nullable=False),
        sa.Column("odi_number", sa.BigInteger(), nullable=False),
        sa.Column("make", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_year", sa.SmallInteger(), nullable=False),
        sa.Column("manufacturer", sa.Text(), nullable=True),
        sa.Column("raw_components", sa.Text(), nullable=False),
        sa.Column("components", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("date_of_incident", sa.Date(), nullable=True),
        sa.Column("date_filed", sa.Date(), nullable=True),
        sa.Column("date_incident_raw", sa.Text(), nullable=True),
        sa.Column("crash", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("fire", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("injuries", sa.Integer(), server_default="0", nullable=False),
        sa.Column("deaths", sa.Integer(), server_default="0", nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("raw_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "synced_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("source_type = 'complaint'", name="ck_complaints_source_type"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "odi_number", "make", "model", "model_year", name="uq_complaints_odi_vehicle"
        ),
    )
    op.create_index("idx_complaints_vehicle", "complaints", ["make", "model", "model_year"])
    op.create_index(
        "idx_complaints_components", "complaints", ["components"], postgresql_using="gin"
    )

    op.create_table(
        "recalls",
        sa.Column("campaign_number", sa.Text(), nullable=False),
        sa.Column("source_type", sa.Text(), server_default="recall", nullable=False),
        sa.Column("action_number", sa.Text(), nullable=True),
        sa.Column("manufacturer", sa.Text(), nullable=True),
        sa.Column("component", sa.Text(), nullable=False),
        sa.Column("report_received_date", sa.Date(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("consequence", sa.Text(), nullable=False),
        sa.Column("remedy", sa.Text(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("park_it", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("park_outside", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("ota_update", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("raw_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "synced_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("source_type = 'recall'", name="ck_recalls_source_type"),
        sa.PrimaryKeyConstraint("campaign_number"),
    )

    op.create_table(
        "recall_vehicles",
        sa.Column("campaign_number", sa.Text(), nullable=False),
        sa.Column("make", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_year", sa.SmallInteger(), nullable=False),
        sa.Column(
            "synced_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["campaign_number"], ["recalls.campaign_number"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("campaign_number", "make", "model", "model_year"),
    )
    op.create_index("idx_recall_vehicles_lookup", "recall_vehicles", ["make", "model", "model_year"])

    op.create_table(
        "sync_runs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("source_type", sa.Text(), nullable=False),
        sa.Column("make", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_year", sa.SmallInteger(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("record_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "source_type IN ('complaint', 'recall')", name="ck_sync_runs_source_type"
        ),
        sa.CheckConstraint("status IN ('success', 'empty', 'error')", name="ck_sync_runs_status"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_sync_runs_latest",
        "sync_runs",
        ["source_type", "make", "model", "model_year", "status", "finished_at"],
    )


def downgrade() -> None:
    op.drop_index("idx_sync_runs_latest", table_name="sync_runs")
    op.drop_table("sync_runs")
    op.drop_index("idx_recall_vehicles_lookup", table_name="recall_vehicles")
    op.drop_table("recall_vehicles")
    op.drop_table("recalls")
    op.drop_index("idx_complaints_components", table_name="complaints")
    op.drop_index("idx_complaints_vehicle", table_name="complaints")
    op.drop_table("complaints")
