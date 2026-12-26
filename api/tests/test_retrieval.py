from datetime import date, datetime, timezone
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from ev_finder.models import Recall, RecallVehicle, SyncRun
from collections import Counter

from ev_finder.retrieval import (
    bm25_hybrid_search,
    compute_bm25_scores,
    lookup_recalls_sql,
    parse_tsv_counts,
)
from ev_finder.vector_store import (
    batch_upsert_documents,
    delete_stale_documents,
    check_vector_table,
)

TEST_TABLE = "ev_documents"
TEST_DIM = 768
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
    sync_engine, embeddings = pg_test_env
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


@pytest.fixture
def pg_test_env(clean_db: Engine) -> Any:
    return clean_db, DeterministicFakeEmbedding(size=TEST_DIM)


def test_check_vector_table_reports_wrong_size_and_missing_table(clean_db: Engine) -> None:
    check_vector_table(clean_db, table_name=TEST_TABLE, vector_size=TEST_DIM)
    with pytest.raises(ValueError, match="expected 'vector\\(32\\)'"):
        check_vector_table(clean_db, table_name=TEST_TABLE, vector_size=32)
    with pytest.raises(ValueError, match="alembic upgrade head"):
        check_vector_table(clean_db, table_name="missing_table", vector_size=TEST_DIM)


def test_unused_hnsw_index_is_gone(clean_db: Engine) -> None:
    with clean_db.connect() as conn:
        names = conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = 'ev_documents'")
        ).scalars().all()
    assert "idx_ev_documents_vehicle" in names
    assert not [n for n in names if "hnsw" in n]


def test_batch_upsert_idempotent_and_rejects_vin(pg_test_env: Any) -> None:
    sync_engine, embeddings = pg_test_env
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


def test_lookup_recalls_sql_dedupes_and_tracks_sync_date(db_session: Session) -> None:
    session = db_session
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


def _doc(n: int, content: str, model: str = "IONIQ 5") -> Document:
    return Document(
        id=f"00000000-0000-5000-8000-0000000000{n:02d}",
        page_content=content,
        metadata={"source_type": "complaint", "record_id": str(n), "make": "HYUNDAI",
                  "model": model, "model_year": 2022, "component": "STEERING",
                  "record_date": "2024-01-01"},
    )


def _contents(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        return list(conn.execute(text("SELECT content FROM ev_documents ORDER BY content")).scalars())


def test_reindexing_updates_changed_text_and_removes_leftovers(pg_test_env: Any) -> None:
    engine, embeddings = pg_test_env
    batch_upsert_documents(
        engine, embeddings, table_name=TEST_TABLE,
        documents=[_doc(1, "a same"), _doc(2, "b call 555-234-5678"), _doc(3, "c leftover"),
                   _doc(4, "d other car", model="IONIQ 5 N")],
    )
    current = [_doc(1, "a same"), _doc(2, "b call [phone removed]")]
    assert batch_upsert_documents(
        engine, embeddings, table_name=TEST_TABLE, documents=current, skip_existing=True
    ) == 1  # only the changed one is embedded again
    assert delete_stale_documents(
        engine, table_name=TEST_TABLE, make="HYUNDAI", model="IONIQ 5", documents=current
    ) == 1
    assert _contents(engine) == ["a same", "b call [phone removed]", "d other car"]


def test_no_documents_never_wipes_a_car(pg_test_env: Any) -> None:
    engine, embeddings = pg_test_env
    batch_upsert_documents(engine, embeddings, table_name=TEST_TABLE, documents=[_doc(1, "a")])
    assert delete_stale_documents(
        engine, table_name=TEST_TABLE, make="HYUNDAI", model="IONIQ 5", documents=[]
    ) == 0
    assert _contents(engine) == ["a"]
