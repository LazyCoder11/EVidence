import os
from datetime import date, datetime, timezone
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ev_finder.config import get_settings
from ev_finder.db import make_engine, make_session_factory
from ev_finder.models import Recall, RecallVehicle, SyncRun
from collections import Counter

from ev_finder.retrieval import (
    bm25_hybrid_search,
    build_metadata_filter,
    compute_bm25_scores,
    hybrid_search,
    lookup_recalls_sql,
    parse_tsv_counts,
)
from ev_finder.vector_store import (
    batch_upsert_documents,
    build_pg_engine,
    ensure_vector_table,
    open_vector_store,
)

TEST_TABLE = "ev_documents_test"
TEST_DIM = 32
TEST_MAKE = "__TEST_HYUNDAI__"
TEST_MODEL = "__TEST_IONIQ 5__"


def test_parse_tsv_counts_and_bm25_idf() -> None:
    counts = parse_tsv_counts("'batteri':3,12 'car':1 'deadfront':8 'ioniq':2 'don''t':5")
    assert counts == Counter({"batteri": 2, "deadfront": 1, "don't": 1})
    assert parse_tsv_counts("") == Counter()
    assert parse_tsv_counts(None) == Counter()

    # Rare term ("deadfront") must outscore common term ("power") under BM25
    docs = [
        Counter({"power": 1, "fail": 1}),
        Counter({"power": 1, "fail": 1}),
        Counter({"power": 1, "deadfront": 1}),
    ]
    rare_scores = compute_bm25_scores(Counter({"power": 1, "deadfront": 1}), docs)
    assert rare_scores[2] > rare_scores[0]
    assert rare_scores[2] > rare_scores[1]
    assert compute_bm25_scores(Counter({"missing": 1}), docs) == [0.0, 0.0, 0.0]


def test_bm25_hybrid_search_stemming_and_filters(pg_test_env: Any) -> None:
    sync_engine, _, embeddings = pg_test_env
    docs = [
        Document(
            id="00000000-0000-5000-8000-000000000021",
            page_content="Headlight flicker during night driving after software update.",
            metadata={
                "source_type": "complaint",
                "record_id": "3001",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2022,
                "component": "EXTERIOR LIGHTING",
                "record_date": "2024-05-01",
            },
        ),
        Document(
            id="00000000-0000-5000-8000-000000000022",
            page_content="Rear carpet liner slides forward under hard braking.",
            metadata={
                "source_type": "complaint",
                "record_id": "3002",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2022,
                "component": "UNKNOWN OR OTHER",
                "record_date": "2024-06-01",
            },
        ),
        Document(
            id="00000000-0000-5000-8000-000000000023",
            page_content="Headlight flicker reported on 2023 model year.",
            metadata={
                "source_type": "complaint",
                "record_id": "3003",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2023,
                "component": "EXTERIOR LIGHTING",
                "record_date": "2024-07-01",
            },
        ),
    ]
    batch_upsert_documents(sync_engine, embeddings, table_name=TEST_TABLE, documents=docs)

    # Stemming matches "headlights flickering" -> "headlight flicker"; year filter excludes 2023
    res = bm25_hybrid_search(
        sync_engine,
        embeddings,
        "2022 Ioniq 5 headlights flickering at night",
        make="HYUNDAI",
        model="IONIQ 5",
        model_year=2022,
        table_name=TEST_TABLE,
        k=3,
    )
    assert [d.metadata["record_id"] for d, _ in res] == ["3001", "3002"]
    assert res[0][1] > res[1][1]


def test_build_metadata_filter() -> None:
    flt = build_metadata_filter(
        make="hyundai",
        model="ioniq 5",
        model_year=2022,
        source_type="complaint",
        component="electrical",
    )
    assert flt == {
        "$and": [
            {"make": "HYUNDAI"},
            {"model": "IONIQ 5"},
            {"model_year": 2022},
            {"source_type": "complaint"},
            {"component": {"$ilike": "%electrical%"}},
        ]
    }


@pytest.fixture
def pg_test_env() -> Any:
    settings = get_settings()
    raw_url = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    if not raw_url:
        pytest.skip("No DATABASE_URL configured for Postgres retrieval tests")

    sync_engine = make_engine(settings.sqlalchemy_database_url)
    pg_engine = build_pg_engine(settings.asyncpg_database_url)
    embeddings = DeterministicFakeEmbedding(size=TEST_DIM)

    with sync_engine.begin() as conn:
        conn.execute(text(f'DROP TABLE IF EXISTS "public"."{TEST_TABLE}"'))

    ensure_vector_table(
        pg_engine, sync_engine, table_name=TEST_TABLE, vector_size=TEST_DIM
    )
    try:
        yield sync_engine, pg_engine, embeddings
    finally:
        with sync_engine.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "public"."{TEST_TABLE}"'))


def test_vector_table_idempotent_and_dimension_check(pg_test_env: Any) -> None:
    sync_engine, pg_engine, _ = pg_test_env
    # Calling again with matching dimension succeeds
    ensure_vector_table(
        pg_engine, sync_engine, table_name=TEST_TABLE, vector_size=TEST_DIM
    )
    # Wrong dimension raises loudly instead of corrupting the table
    with pytest.raises(ValueError, match="expected 'vector\\(768\\)'"):
        ensure_vector_table(
            pg_engine, sync_engine, table_name=TEST_TABLE, vector_size=768
        )


def test_batch_upsert_idempotent_and_rejects_vin(pg_test_env: Any) -> None:
    sync_engine, _, embeddings = pg_test_env
    docs = [
        Document(
            id="00000000-0000-5000-8000-000000000001",
            page_content="ICCU failure caused sudden loss of power on freeway.",
            metadata={
                "source_type": "complaint",
                "record_id": "1001",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2022,
                "component": "ELECTRICAL SYSTEM,POWER TRAIN",
                "record_date": "2024-05-01",
                "crash": False,
            },
        ),
        Document(
            id="00000000-0000-5000-8000-000000000002",
            page_content="Headlights flicker during night driving.",
            metadata={
                "source_type": "complaint",
                "record_id": "1002",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2023,
                "component": "EXTERIOR LIGHTING",
                "record_date": "2025-01-10",
                "crash": False,
            },
        ),
    ]
    assert batch_upsert_documents(
        sync_engine, embeddings, table_name=TEST_TABLE, documents=docs
    ) == 2
    assert batch_upsert_documents(
        sync_engine, embeddings, table_name=TEST_TABLE, documents=docs
    ) == 2

    with sync_engine.connect() as conn:
        cnt = conn.execute(text(f'SELECT COUNT(*) FROM "public"."{TEST_TABLE}"')).scalar()
    assert cnt == 2

    bad_doc = Document(
        id="00000000-0000-5000-8000-000000000099",
        page_content="Should be rejected.",
        metadata={
            "source_type": "complaint",
            "record_id": "9999",
            "make": "HYUNDAI",
            "model": "IONIQ 5",
            "model_year": 2022,
            "component": "ELECTRICAL SYSTEM",
            "vin": "FAKEVIN123",
        },
    )
    with pytest.raises(ValueError, match="Forbidden key"):
        batch_upsert_documents(
            sync_engine, embeddings, table_name=TEST_TABLE, documents=[bad_doc]
        )


def test_hybrid_search_filters_and_no_fts_mutation_bug(pg_test_env: Any) -> None:
    sync_engine, pg_engine, embeddings = pg_test_env
    docs = [
        Document(
            id="00000000-0000-5000-8000-000000000011",
            page_content="2022 ICCU fuse blew causing loss of propulsion power.",
            metadata={
                "source_type": "complaint",
                "record_id": "2001",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2022,
                "component": "ELECTRICAL SYSTEM,POWER TRAIN",
                "record_date": "2024-03-01",
            },
        ),
        Document(
            id="00000000-0000-5000-8000-000000000012",
            page_content="2023 liftgate unexpectedly reversed direction and closed.",
            metadata={
                "source_type": "complaint",
                "record_id": "2002",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2023,
                "component": "STRUCTURE",
                "record_date": "2025-04-01",
            },
        ),
        Document(
            id="00000000-0000-5000-8000-000000000013",
            page_content="2022 recall for shifter control unit software rollaway.",
            metadata={
                "source_type": "recall",
                "record_id": "22V324000",
                "make": "HYUNDAI",
                "model": "IONIQ 5",
                "model_year": 2022,
                "component": "PARKING BRAKE:ELECTRICAL",
                "record_date": "2022-05-11",
            },
        ),
    ]
    batch_upsert_documents(
        sync_engine, embeddings, table_name=TEST_TABLE, documents=docs
    )
    store = open_vector_store(pg_engine, embeddings, table_name=TEST_TABLE)

    # Query 1: exact keyword hit via FTS + year filter
    res1 = hybrid_search(
        store,
        "ICCU fuse blew",
        make="HYUNDAI",
        model="IONIQ 5",
        model_year=2022,
        source_type="complaint",
        table_name=TEST_TABLE,
        k=5,
    )
    assert [d.metadata["record_id"] for d, _ in res1] == ["2001"]

    # Query 2: completely different query verifies fts_query was NOT stuck on query 1
    res2 = hybrid_search(
        store,
        "liftgate reversed",
        make="HYUNDAI",
        model="IONIQ 5",
        table_name=TEST_TABLE,
        k=5,
    )
    assert res2[0][0].metadata["record_id"] == "2002"

    # Query 3: component ilike filter narrows to recall
    res3 = hybrid_search(
        store,
        "rollaway",
        make="HYUNDAI",
        model="IONIQ 5",
        component="PARKING BRAKE",
        table_name=TEST_TABLE,
        k=5,
    )
    assert [d.metadata["record_id"] for d, _ in res3] == ["22V324000"]


def test_lookup_recalls_sql_dedupes_and_tracks_sync_date() -> None:
    settings = get_settings()
    if not settings.database_url:
        pytest.skip("No DATABASE_URL configured")

    engine = make_engine(settings.sqlalchemy_database_url)
    session: Session = make_session_factory(engine)()

    def cleanup() -> None:
        session.rollback()
        session.query(SyncRun).filter(SyncRun.make == TEST_MAKE).delete()
        session.query(RecallVehicle).filter(RecallVehicle.make == TEST_MAKE).delete()
        session.query(Recall).filter(Recall.campaign_number.like("TESTR%")).delete()
        session.commit()

    cleanup()
    try:
        # Before sync: has_successful_sync is False
        empty_res = lookup_recalls_sql(session, make=TEST_MAKE, model=TEST_MODEL, model_year=2025)
        assert empty_res.recalls == []
        assert empty_res.has_successful_sync is False
        assert empty_res.last_synced_at is None

        rec = Recall(
            campaign_number="TESTR24V868",
            manufacturer="Test Co",
            component="ELECTRICAL SYSTEM",
            report_received_date=date(2024, 11, 18),
            summary="Test ICCU recall",
            consequence="Loss of power",
            remedy="Replace ICCU",
            raw_json={},
        )
        session.add(rec)
        session.flush()
        session.add_all(
            [
                RecallVehicle(
                    campaign_number="TESTR24V868", make=TEST_MAKE, model=TEST_MODEL, model_year=2022
                ),
                RecallVehicle(
                    campaign_number="TESTR24V868", make=TEST_MAKE, model=TEST_MODEL, model_year=2023
                ),
                SyncRun(
                    source_type="recall",
                    make=TEST_MAKE,
                    model=TEST_MODEL,
                    model_year=2022,
                    status="success",
                    record_count=1,
                    http_status=200,
                    started_at=datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc),
                    finished_at=datetime(2026, 12, 25, 10, 1, tzinfo=timezone.utc),
                ),
                SyncRun(
                    source_type="recall",
                    make=TEST_MAKE,
                    model=TEST_MODEL,
                    model_year=2025,
                    status="empty",
                    record_count=0,
                    http_status=400,
                    started_at=datetime(2026, 12, 25, 11, 0, tzinfo=timezone.utc),
                    finished_at=datetime(2026, 12, 25, 11, 1, tzinfo=timezone.utc),
                ),
            ]
        )
        session.commit()

        all_res = lookup_recalls_sql(session, make=TEST_MAKE, model=TEST_MODEL)
        assert [r.campaign_number for r in all_res.recalls] == ["TESTR24V868"]
        assert all_res.model_years_by_campaign == {"TESTR24V868": [2022, 2023]}
        assert all_res.has_successful_sync is True
        assert all_res.last_synced_at == datetime(2026, 12, 25, 11, 1, tzinfo=timezone.utc)

        yr2025_res = lookup_recalls_sql(
            session, make=TEST_MAKE, model=TEST_MODEL, model_year=2025
        )
        assert yr2025_res.recalls == []
        assert yr2025_res.has_successful_sync is True
        assert yr2025_res.last_synced_at == datetime(2026, 12, 25, 11, 1, tzinfo=timezone.utc)
    finally:
        cleanup()
        session.close()
