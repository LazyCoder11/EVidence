import hashlib
import json
import re
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from ev_finder.chunking import complaint_to_documents, recall_to_documents
from ev_finder.models import Complaint, Recall, RecallVehicle
from ev_finder.schemas import assert_no_vin

METADATA_COLUMN_NAMES: list[str] = [
    "source_type",
    "record_id",
    "make",
    "model",
    "model_year",
    "component",
    "record_date",
]

ID_COLUMN = "langchain_id"
CONTENT_COLUMN = "content"
EMBEDDING_COLUMN = "embedding"
METADATA_JSON_COLUMN = "langchain_metadata"
TSV_COLUMN = "content_tsv"
TSV_LANG = "pg_catalog.english"

_SAFE_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def _validate_ident(name: str) -> str:
    if not _SAFE_IDENT.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def check_vector_table(
    sync_engine: Engine,
    *,
    table_name: str,
    vector_size: int,
    schema_name: str = "public",
) -> None:
    """Fail early if the search table is missing or stores a different vector size."""
    table = _validate_ident(table_name)
    schema = _validate_ident(schema_name)

    with sync_engine.connect() as conn:
        col_type = conn.execute(
            text(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = :schema
                  AND c.relname = :table
                  AND a.attname = :col
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """
            ),
            {"schema": schema, "table": table, "col": EMBEDDING_COLUMN},
        ).scalar()

    if col_type is None:
        raise ValueError(
            f"Search table {schema}.{table} does not exist. Run `alembic upgrade head` first."
        )
    expected = f"vector({vector_size})"
    if col_type != expected:
        raise ValueError(
            f"Vector table {schema}.{table} has {EMBEDDING_COLUMN} type {col_type!r}, "
            f"expected {expected!r}. Use a different VECTOR_TABLE_NAME or re-create the table."
        )


def batch_upsert_documents(
    sync_engine: Engine,
    embedding_service: Embeddings,
    *,
    table_name: str,
    documents: Sequence[Document],
    batch_size: int = 64,
    schema_name: str = "public",
    skip_existing: bool = False,
) -> int:
    """Embed and upsert documents in batches into the search table.

    Each batch is one commit, which matters over a slow connection to Neon.
    """
    if not documents:
        return 0
    table = _validate_ident(table_name)
    schema = _validate_ident(schema_name)

    pending: list[Document] = list(documents)
    if skip_existing:
        with sync_engine.connect() as conn:
            stored = dict(
                conn.execute(
                    text(
                        f'SELECT "{ID_COLUMN}"::text, md5("{CONTENT_COLUMN}") '
                        f'FROM "{schema}"."{table}" WHERE "{ID_COLUMN}" = ANY(CAST(:ids AS uuid[]))'
                    ),
                    {"ids": [doc.id for doc in pending if doc.id]},
                ).all()
            )
        pending = [
            doc
            for doc in pending
            if stored.get(doc.id) != hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
        ]
        print(
            f"skip_existing: {len(documents) - len(pending)} unchanged, {len(pending)} to index",
            flush=True,
        )
        if not pending:
            return 0

    cols = [ID_COLUMN, CONTENT_COLUMN, EMBEDDING_COLUMN, TSV_COLUMN] + METADATA_COLUMN_NAMES + [METADATA_JSON_COLUMN]
    quoted_cols = ", ".join(f'"{c}"' for c in cols)
    placeholders = (
        f":{ID_COLUMN}, :{CONTENT_COLUMN}, :{EMBEDDING_COLUMN}, "
        f"to_tsvector('{TSV_LANG}', :{CONTENT_COLUMN}), "
        + ", ".join(f":{c}" for c in METADATA_COLUMN_NAMES)
        + f", :{METADATA_JSON_COLUMN}"
    )
    update_cols = [CONTENT_COLUMN, EMBEDDING_COLUMN, TSV_COLUMN] + METADATA_COLUMN_NAMES + [METADATA_JSON_COLUMN]
    set_clause = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in update_cols)
    upsert_sql = text(
        f'INSERT INTO "{schema}"."{table}" ({quoted_cols}) '
        f'VALUES ({placeholders}) '
        f'ON CONFLICT ("{ID_COLUMN}") DO UPDATE SET {set_clause}'
    )

    total = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        texts = [doc.page_content for doc in batch]
        vectors = embedding_service.embed_documents(texts)
        rows = []
        for doc, vec in zip(batch, vectors):
            if not doc.id:
                raise ValueError("Document must have a deterministic id before upsert")
            assert_no_vin(doc.metadata)
            extra = {
                k: v for k, v in doc.metadata.items() if k not in METADATA_COLUMN_NAMES
            }
            row = {
                ID_COLUMN: doc.id,
                CONTENT_COLUMN: doc.page_content,
                EMBEDDING_COLUMN: str([float(x) for x in vec]),
                METADATA_JSON_COLUMN: json.dumps(extra),
            }
            for col in METADATA_COLUMN_NAMES:
                row[col] = doc.metadata.get(col)
            rows.append(row)

        for attempt in range(3):
            try:
                with sync_engine.begin() as conn:
                    conn.execute(upsert_sql, rows)
                break
            except OperationalError:
                sync_engine.dispose()
                if attempt == 2:
                    raise
        total += len(rows)
        print(f"  upserted {total}/{len(pending)} docs", flush=True)

    return total


def delete_stale_documents(
    sync_engine: Engine,
    *,
    table_name: str,
    make: str,
    model: str,
    documents: Sequence[Document],
) -> int:
    """Remove one car's search entries that its records no longer produce.

    `documents` must be the car's complete set. An empty set removes nothing, because it
    more likely means a failed load than a car with no records.
    """
    if not documents:
        return 0
    table = _validate_ident(table_name)
    with sync_engine.begin() as conn:
        return conn.execute(
            text(
                f'DELETE FROM "{table}" WHERE make = :make AND model = :model '
                f'AND NOT ("{ID_COLUMN}" = ANY(CAST(:ids AS uuid[])))'
            ),
            {"make": make, "model": model, "ids": [d.id for d in documents]},
        ).rowcount


def build_documents_from_db(
    session: Session,
    *,
    make: str,
    model: str,
    years: Sequence[int] | None = None,
) -> list[Document]:
    canon_make = make.strip().upper()
    canon_model = model.strip().upper()

    c_stmt = select(Complaint).where(
        Complaint.make == canon_make, Complaint.model == canon_model
    )
    if years:
        c_stmt = c_stmt.where(Complaint.model_year.in_(list(years)))
    c_stmt = c_stmt.order_by(Complaint.model_year, Complaint.odi_number)

    r_stmt = (
        select(Recall, RecallVehicle)
        .join(RecallVehicle, RecallVehicle.campaign_number == Recall.campaign_number)
        .where(
            RecallVehicle.make == canon_make,
            RecallVehicle.model == canon_model,
        )
    )
    if years:
        r_stmt = r_stmt.where(RecallVehicle.model_year.in_(list(years)))
    r_stmt = r_stmt.order_by(RecallVehicle.model_year, Recall.campaign_number)

    docs: list[Document] = []
    for complaint in session.scalars(c_stmt):
        docs.extend(complaint_to_documents(complaint))
    for recall, link in session.execute(r_stmt):
        docs.extend(recall_to_documents(recall, link))
    return docs
