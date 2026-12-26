import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from ev_finder.citations import COUNTS_DISCLAIMER
from ev_finder.config import get_settings
from ev_finder.counts import count_by_year
from ev_finder.db import make_engine, make_session_factory


@pytest.fixture
def live_session() -> Session:
    settings = get_settings()
    if not settings.database_url:
        pytest.skip("No DATABASE_URL configured")
    engine = make_engine(settings.sqlalchemy_database_url)
    session = make_session_factory(engine)()
    try:
        yield session
    finally:
        session.close()


def test_count_ioniq5_matches_hand_checked_sql(live_session: Session) -> None:
    res = count_by_year(live_session, make="HYUNDAI", model="IONIQ 5")

    assert [(r.model_year, r.complaint_count, r.recall_count) for r in res.rows] == [
        (2022, 410, 3),
        (2023, 392, 4),
        (2024, 232, 3),
        (2025, 314, 9),
    ]
    assert res.total_complaints == 1348
    # Multi-year campaigns must NOT be double-counted (19 links -> 14 unique campaigns)
    assert res.total_distinct_recalls == 14
    assert res.disclaimer == COUNTS_DISCLAIMER
    assert res.last_synced_at is not None


def test_count_component_and_keyword_match_raw_sql(live_session: Session) -> None:
    # Component filter matches exact SQL unnest check
    comp_res = count_by_year(
        live_session, make="HYUNDAI", model="IONIQ 5", component="STEERING"
    )
    sql_comp = live_session.execute(
        text(
            """
            SELECT model_year, COUNT(DISTINCT odi_number)
            FROM complaints
            WHERE make = 'HYUNDAI' AND model = 'IONIQ 5'
              AND EXISTS (SELECT 1 FROM unnest(components) AS c WHERE c ILIKE '%STEERING%')
            GROUP BY model_year ORDER BY model_year
            """
        )
    ).all()
    assert [(r.model_year, r.complaint_count) for r in comp_res.rows if r.complaint_count > 0] == [
        (int(y), int(c)) for y, c in sql_comp
    ]

    # Keyword filter matches exact SQL ILIKE check
    kw_res = count_by_year(
        live_session, make="HYUNDAI", model="IONIQ 5", keyword="ICCU"
    )
    sql_kw = live_session.execute(
        text(
            """
            SELECT model_year, COUNT(DISTINCT odi_number)
            FROM complaints
            WHERE make = 'HYUNDAI' AND model = 'IONIQ 5'
              AND summary ILIKE '%ICCU%'
            GROUP BY model_year ORDER BY model_year
            """
        )
    ).all()
    assert [(r.model_year, r.complaint_count) for r in kw_res.rows if r.complaint_count > 0] == [
        (int(y), int(c)) for y, c in sql_kw
    ]


def test_count_filters_are_parameterized_against_sql_injection(live_session: Session) -> None:
    res = count_by_year(
        live_session,
        make="HYUNDAI",
        model="IONIQ 5",
        component="'; DROP TABLE complaints; --",
        keyword="' OR '1'='1",
    )
    assert res.total_complaints == 0
    still_exists = live_session.execute(text("SELECT COUNT(*) FROM complaints")).scalar()
    assert still_exists >= 1348
