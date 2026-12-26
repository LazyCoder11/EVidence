"""Drop the HNSW index, which Postgres never chose for our per-vehicle searches.

Every search filters to one vehicle first, so an exact scan of those rows is both
fast and more accurate than an approximate index.

Revision ID: 0003
Revises: 0002
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_ev_documents_embedding_hnsw")


def downgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_ev_documents_embedding_hnsw "
        "ON ev_documents USING hnsw (embedding vector_cosine_ops)"
    )
