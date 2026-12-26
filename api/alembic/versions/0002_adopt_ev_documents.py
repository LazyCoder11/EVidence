"""Bring the search table ev_documents under migrations.

It used to be created by the indexing command. On a database that already has it,
this migration leaves the table and its rows as they are.

Revision ID: 0002
Revises: 0001
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ev_documents (
            langchain_id UUID PRIMARY KEY,
            content TEXT NOT NULL,
            embedding vector(768) NOT NULL,
            content_tsv TSVECTOR NOT NULL,
            source_type TEXT NOT NULL,
            record_id TEXT NOT NULL,
            make TEXT NOT NULL,
            model TEXT NOT NULL,
            model_year INTEGER NOT NULL,
            component TEXT NOT NULL,
            record_date TEXT,
            langchain_metadata JSON
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ev_documents_vehicle "
        "ON ev_documents (make, model, model_year)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ev_documents_source_type ON ev_documents (source_type)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ev_documents_tsv ON ev_documents USING gin (content_tsv)"
    )


def downgrade() -> None:
    # Rows can be rebuilt from complaints and recalls with `ev_finder.cli index`.
    op.execute("DROP TABLE IF EXISTS ev_documents")
