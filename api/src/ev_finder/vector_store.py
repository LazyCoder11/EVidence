import json
import re
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from ev_finder.chunking import complaint_to_documents, recall_to_documents
from ev_finder.models import Complaint, Recall, RecallVehicle
from ev_finder.schemas import assert_no_vin

METADATA_COLUMN_DEFS: tuple[Column, ...] = (
    Column(name="source_type", data_type="TEXT", nullable=False),
    Column(name="record_id", data_type="TEXT", nullable=False),
    Column(name="make", data_type="TEXT", nullable=False),
    Column(name="model", data_type="TEXT", nullable=False),
    Column(name="model_year", data_type="INTEGER", nullable=False),
    Column(name="component", data_type="TEXT", nullable=False),
    Column(name="record_date", data_type="TEXT", nullable=True),
)
METADATA_COLUMN_NAMES: list[str] = [c.name for c in METADATA_COLUMN_DEFS]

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


def build_pg_engine(asyncpg_url: str) -> PGEngine:
    return PGEngine.from_connection_string(url=asyncpg_url)


def make_hybrid_config(
    *,
    table_name: str,
    fts_query: str = "",
    k: int = 8,
    candidate_k: int | None = None,
    rrf_k: int = 60,
) -> HybridSearchConfig:
    """Build a fresh HybridSearchConfig per query (avoids fts_query mutation bug)."""
    cand = candidate_k if candidate_k is not None else max(24, k * 3)
    return HybridSearchConfig(
        tsv_column=TSV_COLUMN,
        tsv_lang=TSV_LANG,
        fts_query=fts_query,
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={"rrf_k": rrf_k, "fetch_top_k": k},
        primary_top_k=cand,
        secondary_top_k=cand,
        index_name=f"{table_name}_tsv_idx",
        index_type="GIN",
    )


def ensure_vector_table(
    pg_engine: PGEngine,
    sync_engine: Engine,
    *,
    table_name: str,
    vector_size: int,
    schema_name: str = "public",
) -> None:
    """Idempotently initialize the PGVectorStore table and verify embedding dims."""
    table = _validate_ident(table_name)
    schema = _validate_ident(schema_name)

    with sync_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT to_regclass(:full_name)"),
            {"full_name": f"{schema}.{table}"},
        ).scalar()

    if exists is None:
        pg_engine.init_vectorstore_table(
            table_name=table,
            vector_size=vector_size,
            schema_name=schema,
            content_column=CONTENT_COLUMN,
            embedding_column=EMBEDDING_COLUMN,
            metadata_columns=list(METADATA_COLUMN_DEFS),
            metadata_json_column=METADATA_JSON_COLUMN,
            id_column=ID_COLUMN,
            overwrite_existing=False,
            store_metadata=True,
            hybrid_search_config=make_hybrid_config(table_name=table),
        )
        with sync_engine.begin() as conn:
            conn.execute(
                text(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table}_vehicle" '
                    f'ON "{schema}"."{table}" ("make", "model", "model_year")'
                )
            )
            conn.execute(
                text(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table}_source_type" '
                    f'ON "{schema}"."{table}" ("source_type")'
                )
            )
            conn.execute(
                text(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table}_tsv" '
                    f'ON "{schema}"."{table}" USING gin ("{TSV_COLUMN}")'
                )
            )
            conn.execute(
                text(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table}_embedding_hnsw" '
                    f'ON "{schema}"."{table}" USING hnsw ("{EMBEDDING_COLUMN}" vector_cosine_ops)'
                )
            )
        return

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

    expected = f"vector({vector_size})"
    if col_type != expected:
        raise ValueError(
            f"Vector table {schema}.{table} has {EMBEDDING_COLUMN} type {col_type!r}, "
            f"expected {expected!r}. Use a different VECTOR_TABLE_NAME or re-create the table."
        )


def open_vector_store(
    pg_engine: PGEngine,
    embedding_service: Embeddings,
    *,
    table_name: str,
    schema_name: str = "public",
) -> PGVectorStore:
    return PGVectorStore.create_sync(
        engine=pg_engine,
        embedding_service=embedding_service,
        table_name=_validate_ident(table_name),
        schema_name=_validate_ident(schema_name),
        content_column=CONTENT_COLUMN,
        embedding_column=EMBEDDING_COLUMN,
        metadata_columns=METADATA_COLUMN_NAMES,
        id_column=ID_COLUMN,
        metadata_json_column=METADATA_JSON_COLUMN,
        hybrid_search_config=make_hybrid_config(table_name=table_name),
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
    """Embed and upsert documents in batches into the PGVectorStore-managed table.

    Uses the exact same column layout, UUID IDs, JSON metadata column, and
    `to_tsvector` population as `PGVectorStore.aadd_embeddings`, without paying
    one network commit per row against Neon.
    """
    if not documents:
        return 0
    table = _validate_ident(table_name)
    schema = _validate_ident(schema_name)

    pending: list[Document] = list(documents)
    if skip_existing:
        all_ids = [doc.id for doc in pending if doc.id]
        if all_ids:
            with sync_engine.connect() as conn:
                existing_ids = set(
                    conn.execute(
                        text(
                            f'SELECT "{ID_COLUMN}"::text FROM "{schema}"."{table}" '
                            f'WHERE "{ID_COLUMN}" = ANY(CAST(:ids AS uuid[]))'
                        ),
                        {"ids": all_ids},
                    ).scalars()
                )
            pending = [doc for doc in pending if doc.id not in existing_ids]
            print(
                f"skip_existing: {len(existing_ids)} already indexed, {len(pending)} remaining",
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
