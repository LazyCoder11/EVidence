import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.documents import Document
from langchain_postgres import PGVectorStore
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from ev_finder.models import Recall, RecallVehicle, SyncRun
from ev_finder.vector_store import (
    CONTENT_COLUMN,
    EMBEDDING_COLUMN,
    ID_COLUMN,
    METADATA_COLUMN_NAMES,
    METADATA_JSON_COLUMN,
    TSV_COLUMN,
    TSV_LANG,
    _validate_ident,
    make_hybrid_config,
)

# Domain boilerplate words excluded from BM25 scoring (already filtered by metadata or generic)
_BM25_STOPWORDS = frozenset(
    {
        "hyundai", "ioniq", "tesla", "chevrolet", "chevy", "bolt",
        "2020", "2021", "2022", "2023", "2024", "2025",
        "car", "vehicle", "problem", "issue", "error", "warning", "mode",
    }
)
_TSV_LEXEME_RE = re.compile(r"'((?:[^']|'')+)':([0-9,ABC]+)")


def parse_tsv_counts(tsv: str | None) -> Counter[str]:
    """Parse PostgreSQL `tsvector::text` into stemmed lexeme -> term-frequency counts."""
    counts: Counter[str] = Counter()
    if not tsv:
        return counts
    for lexeme, pos_str in _TSV_LEXEME_RE.findall(tsv):
        word = lexeme.replace("''", "'")
        if word in _BM25_STOPWORDS or len(word) < 2:
            continue
        counts[word] += len(pos_str.split(","))
    return counts


def compute_bm25_scores(
    query_counts: Counter[str],
    doc_counters: list[Counter[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 scores over pre-stemmed lexeme frequency counters."""
    n = len(doc_counters)
    if n == 0 or not query_counts:
        return [0.0] * n

    doc_lens = [sum(c.values()) for c in doc_counters]
    avgdl = sum(doc_lens) / n
    if avgdl <= 0:
        return [0.0] * n

    df: Counter[str] = Counter()
    for c in doc_counters:
        for term in c:
            df[term] += 1

    q_terms = set(query_counts)
    scores: list[float] = []
    for i, c in enumerate(doc_counters):
        score = 0.0
        dl = doc_lens[i]
        for term in q_terms:
            tf = c.get(term, 0)
            if tf == 0:
                continue
            idf = math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        scores.append(score)
    return scores


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-12:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def build_metadata_filter(
    *,
    make: str,
    model: str,
    model_year: int | None = None,
    source_type: str | None = None,
    component: str | None = None,
) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = [
        {"make": make.strip().upper()},
        {"model": model.strip().upper()},
    ]
    if model_year is not None:
        conditions.append({"model_year": int(model_year)})
    if source_type is not None:
        conditions.append({"source_type": source_type.strip().lower()})
    if component and component.strip():
        conditions.append({"component": {"$ilike": f"%{component.strip()}%"}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def hybrid_search(
    store: PGVectorStore,
    query: str,
    *,
    make: str,
    model: str,
    table_name: str,
    model_year: int | None = None,
    source_type: str | None = None,
    component: str | None = None,
    k: int = 8,
    candidate_k: int | None = None,
    rrf_k: int = 60,
) -> list[tuple[Document, float]]:
    """Run metadata-filtered PGVectorStore hybrid retrieval (vector + plainto_tsquery RRF)."""
    flt = build_metadata_filter(
        make=make,
        model=model,
        model_year=model_year,
        source_type=source_type,
        component=component,
    )
    hybrid_cfg = make_hybrid_config(
        table_name=table_name,
        fts_query=query,
        k=k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )
    query_vector = store.embeddings.embed_query(query)
    return store.similarity_search_with_score_by_vector(
        embedding=query_vector,
        k=k,
        filter=flt,
        hybrid_search_config=hybrid_cfg,
    )


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _build_or_tsquery(query: str) -> str:
    """Build a safe OR-joined Postgres tsquery from alphanumeric tokens."""
    seen: set[str] = set()
    kept: list[str] = []
    for tok in _TOKEN_RE.findall(query.lower()):
        if tok in _BM25_STOPWORDS or len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        kept.append(tok)
    return " | ".join(kept)


def bm25_hybrid_search(
    sync_engine: Engine,
    embedding_service: Any,
    query: str,
    *,
    make: str,
    model: str,
    table_name: str,
    model_year: int | None = None,
    source_type: str | None = None,
    component: str | None = None,
    k: int = 8,
    candidate_k: int = 100,
    dense_weight: float = 0.3,
    bm25_weight: float = 0.7,
    schema_name: str = "public",
) -> list[tuple[Document, float]]:
    """Fast hybrid search: single-round-trip Postgres shortlist + stemmed BM25 + dense.

    Uses the `HNSW` vector index and `GIN` `content_tsv` index to cap retrieved
    rows at <= `2 * candidate_k` regardless of total table size, then scores
    Okapi BM25 + normalized cosine similarity in memory.
    """
    table = _validate_ident(table_name)
    schema = _validate_ident(schema_name)

    where_parts = ['"make" = :make', '"model" = :model']
    params: dict[str, Any] = {
        "make": make.strip().upper(),
        "model": model.strip().upper(),
        "q_text": query,
        "cand_k": int(candidate_k),
    }
    if model_year is not None:
        where_parts.append('"model_year" = :model_year')
        params["model_year"] = int(model_year)
    if source_type is not None:
        where_parts.append('"source_type" = :source_type')
        params["source_type"] = source_type.strip().lower()
    if component and component.strip():
        where_parts.append('"component" ILIKE :component')
        params["component"] = f"%{component.strip()}%"
    where_sql = " AND ".join(where_parts)

    select_cols = ", ".join(
        f't."{c}"'
        for c in [ID_COLUMN, CONTENT_COLUMN] + METADATA_COLUMN_NAMES + [METADATA_JSON_COLUMN]
    )
    qvec = str([float(x) for x in embedding_service.embed_query(query)])
    or_q = _build_or_tsquery(query)
    params["qvec"] = qvec
    params["or_q"] = or_q

    if or_q:
        cte_sql = f"""
            WITH q AS (
                SELECT to_tsvector('{TSV_LANG}', :q_text) AS q_tsv,
                       to_tsquery('{TSV_LANG}', :or_q) AS q_or
            ),
            dense AS (
                SELECT "{ID_COLUMN}"
                FROM "{schema}"."{table}"
                WHERE {where_sql}
                ORDER BY "{EMBEDDING_COLUMN}" <=> CAST(:qvec AS vector)
                LIMIT :cand_k
            ),
            sparse AS (
                SELECT t."{ID_COLUMN}"
                FROM "{schema}"."{table}" t, q
                WHERE {where_sql} AND t."{TSV_COLUMN}" @@ q.q_or
                ORDER BY ts_rank(t."{TSV_COLUMN}", q.q_or) DESC
                LIMIT :cand_k
            ),
            shortlist AS (
                SELECT "{ID_COLUMN}" FROM dense
                UNION
                SELECT "{ID_COLUMN}" FROM sparse
            )
            SELECT {select_cols},
                   t."{TSV_COLUMN}"::text AS _tsv,
                   1.0 - (t."{EMBEDDING_COLUMN}" <=> CAST(:qvec AS vector)) AS _cos,
                   q.q_tsv::text AS _q_tsv
            FROM "{schema}"."{table}" t
            JOIN shortlist s ON s."{ID_COLUMN}" = t."{ID_COLUMN}"
            CROSS JOIN q
        """
    else:
        cte_sql = f"""
            WITH q AS (
                SELECT to_tsvector('{TSV_LANG}', :q_text) AS q_tsv
            ),
            shortlist AS (
                SELECT "{ID_COLUMN}"
                FROM "{schema}"."{table}"
                WHERE {where_sql}
                ORDER BY "{EMBEDDING_COLUMN}" <=> CAST(:qvec AS vector)
                LIMIT :cand_k
            )
            SELECT {select_cols},
                   t."{TSV_COLUMN}"::text AS _tsv,
                   1.0 - (t."{EMBEDDING_COLUMN}" <=> CAST(:qvec AS vector)) AS _cos,
                   q.q_tsv::text AS _q_tsv
            FROM "{schema}"."{table}" t
            JOIN shortlist s ON s."{ID_COLUMN}" = t."{ID_COLUMN}"
            CROSS JOIN q
        """

    with sync_engine.connect() as conn:
        rows = conn.execute(text(cte_sql), params).mappings().all()

    if not rows:
        return []

    q_counts = parse_tsv_counts(rows[0]["_q_tsv"])
    doc_counters = [parse_tsv_counts(row["_tsv"]) for row in rows]
    bm25_raw = compute_bm25_scores(q_counts, doc_counters)
    cos_raw = [float(row["_cos"]) for row in rows]

    bm25_norm = _minmax_normalize(bm25_raw)
    cos_norm = _minmax_normalize(cos_raw)

    scored_indices = sorted(
        range(len(rows)),
        key=lambda i: dense_weight * cos_norm[i] + bm25_weight * bm25_norm[i],
        reverse=True,
    )

    results: list[tuple[Document, float]] = []
    seen_records: set[str] = set()
    for i in scored_indices:
        row = rows[i]
        rid = str(row["record_id"])
        if rid in seen_records:
            continue
        seen_records.add(rid)
        meta: dict[str, Any] = dict(row[METADATA_JSON_COLUMN] or {})
        for col in METADATA_COLUMN_NAMES:
            meta[col] = row[col]
        combined_score = dense_weight * cos_norm[i] + bm25_weight * bm25_norm[i]
        results.append(
            (
                Document(
                    id=str(row[ID_COLUMN]),
                    page_content=str(row[CONTENT_COLUMN]),
                    metadata=meta,
                ),
                float(combined_score),
            )
        )
        if len(results) >= k:
            break

    return results


@dataclass(frozen=True)
class RecallLookupResult:
    recalls: list[Recall]
    model_years_by_campaign: dict[str, list[int]]
    last_synced_at: datetime | None
    has_successful_sync: bool


def lookup_recalls_sql(
    session: Session,
    *,
    make: str,
    model: str,
    model_year: int | None = None,
) -> RecallLookupResult:
    """Authoritative SQL recall lookup by vehicle (never relies on vector similarity)."""
    canon_make = make.strip().upper()
    canon_model = model.strip().upper()

    stmt = (
        select(Recall, RecallVehicle.model_year)
        .join(RecallVehicle, RecallVehicle.campaign_number == Recall.campaign_number)
        .where(
            RecallVehicle.make == canon_make,
            RecallVehicle.model == canon_model,
        )
    )
    if model_year is not None:
        stmt = stmt.where(RecallVehicle.model_year == int(model_year))
    stmt = stmt.order_by(
        Recall.report_received_date.desc().nulls_last(),
        Recall.campaign_number.desc(),
        RecallVehicle.model_year.asc(),
    )

    seen: dict[str, Recall] = {}
    years_map: dict[str, list[int]] = {}
    for recall, yr in session.execute(stmt):
        if recall.campaign_number not in seen:
            seen[recall.campaign_number] = recall
            years_map[recall.campaign_number] = []
        years_map[recall.campaign_number].append(int(yr))

    sync_stmt = select(func.max(SyncRun.finished_at)).where(
        SyncRun.source_type == "recall",
        SyncRun.make == canon_make,
        SyncRun.model == canon_model,
        SyncRun.status.in_(("success", "empty")),
    )
    if model_year is not None:
        sync_stmt = sync_stmt.where(SyncRun.model_year == int(model_year))
    last_synced_at = session.scalar(sync_stmt)

    return RecallLookupResult(
        recalls=list(seen.values()),
        model_years_by_campaign=years_map,
        last_synced_at=last_synced_at,
        has_successful_sync=last_synced_at is not None,
    )
