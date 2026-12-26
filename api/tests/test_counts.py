from sqlalchemy import text
from sqlalchemy.orm import Session

from ev_finder.citations import COUNTS_DISCLAIMER
from ev_finder.counts import count_by_year


def test_counts_by_year_do_not_double_count_multi_year_recalls(seeded_session: Session) -> None:
    res = count_by_year(seeded_session, make="HYUNDAI", model="IONIQ 5")

    assert [(r.model_year, r.complaint_count, r.recall_count) for r in res.rows] == [
        (2022, 2, 3),
        (2023, 1, 3),
        (2024, 0, 3),
        (2025, 0, 3),
    ]
    assert res.total_complaints == 3
    assert res.total_crashes == 1
    assert res.total_distinct_recalls == 7
    assert res.disclaimer == COUNTS_DISCLAIMER
    assert res.last_synced_at is not None


def test_component_filter(seeded_session: Session) -> None:
    res = count_by_year(seeded_session, make="HYUNDAI", model="IONIQ 5", component="STEERING")
    assert [(r.model_year, r.complaint_count) for r in res.rows] == [(2022, 1)]
    assert res.total_distinct_recalls == 0


def test_keyword_filters_recalls_as_well_as_complaints(seeded_session: Session) -> None:
    res = count_by_year(seeded_session, make="HYUNDAI", model="IONIQ 5", keyword="ICCU")
    assert res.total_complaints == 2
    # Only 24V868000 and 24V204000 mention the ICCU; the other five must not be counted.
    assert res.total_distinct_recalls == 2
    assert {r.model_year: r.recall_count for r in res.rows} == {2022: 2, 2023: 2, 2024: 2}


def test_filters_are_safe_against_sql_injection(seeded_session: Session) -> None:
    res = count_by_year(
        seeded_session,
        make="HYUNDAI",
        model="IONIQ 5",
        component="'; DROP TABLE complaints; --",
        keyword="' OR '1'='1",
    )
    assert res.total_complaints == 0
    assert seeded_session.execute(text("SELECT COUNT(*) FROM complaints")).scalar() == 5
