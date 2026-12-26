import os
from typing import Any

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ev_finder.config import get_settings
from ev_finder.db import make_engine, make_session_factory
from ev_finder.loader import load_vehicle_year, upsert_complaints, upsert_recalls
from ev_finder.models import Complaint, Recall, RecallVehicle, SyncRun
from ev_finder.nhtsa_client import NhtsaClient
from ev_finder.schemas import normalize_complaint, normalize_recall

TEST_MAKE = "__TEST_HYUNDAI__"
TEST_MODEL = "__TEST_IONIQ 5__"


def _get_test_session() -> Session | None:
    url = os.environ.get("TEST_DATABASE_URL") or get_settings().database_url
    if not url:
        return None
    engine = make_engine(os.environ.get("TEST_DATABASE_URL") or get_settings().sqlalchemy_database_url)
    return make_session_factory(engine)()


@pytest.fixture
def db_session() -> Any:
    session = _get_test_session()
    if session is None:
        pytest.skip("No DATABASE_URL / TEST_DATABASE_URL configured for Postgres loader tests")
    # Clean synthetic test namespace before and after without touching real rows
    def cleanup() -> None:
        session.rollback()
        session.query(SyncRun).filter(SyncRun.make == TEST_MAKE).delete()
        session.query(RecallVehicle).filter(RecallVehicle.make == TEST_MAKE).delete()
        session.query(Recall).filter(Recall.campaign_number.like("TEST%")).delete()
        session.query(Complaint).filter(Complaint.make == TEST_MAKE).delete()
        session.commit()

    cleanup()
    try:
        yield session
    finally:
        cleanup()
        session.close()


def test_upsert_complaints_is_idempotent_and_strips_vin(
    db_session: Session,
    complaints_sample: dict[str, Any],
) -> None:
    items = [dict(r, vin="FAKEVIN0000") for r in complaints_sample["results"]]
    normalized = [
        normalize_complaint(item, make=TEST_MAKE, model=TEST_MODEL, model_year=2022)
        for item in items
    ]
    # First insert + duplicate inside same batch + re-run
    assert upsert_complaints(db_session, normalized + [normalized[0]]) == len(items)
    db_session.commit()
    assert upsert_complaints(db_session, normalized) == len(items)
    db_session.commit()

    stored = db_session.scalars(
        select(Complaint).where(Complaint.make == TEST_MAKE)
    ).all()
    assert len(stored) == len(items)
    for row in stored:
        assert "vin" not in {k.lower() for k in row.raw_json}


def test_upsert_recalls_dedupes_multi_year_campaign(
    db_session: Session,
    recalls_sample: dict[str, Any],
) -> None:
    raw_24v868 = next(
        r for r in recalls_sample["results"] if r["NHTSACampaignNumber"] == "24V868000"
    )
    payload = dict(raw_24v868, NHTSACampaignNumber="TEST24V868")
    rows = [
        normalize_recall(payload, make=TEST_MAKE, model=TEST_MODEL, model_year=2022),
        normalize_recall(payload, make=TEST_MAKE, model=TEST_MODEL, model_year=2023),
        normalize_recall(payload, make=TEST_MAKE, model=TEST_MODEL, model_year=2024),
    ]
    upsert_recalls(db_session, rows)
    db_session.commit()
    # Re-run to verify idempotency
    upsert_recalls(db_session, rows)
    db_session.commit()

    recall_count = db_session.scalar(
        select(func.count()).select_from(Recall).where(Recall.campaign_number == "TEST24V868")
    )
    link_count = db_session.scalar(
        select(func.count())
        .select_from(RecallVehicle)
        .where(RecallVehicle.make == TEST_MAKE, RecallVehicle.campaign_number == "TEST24V868")
    )
    assert recall_count == 1
    assert link_count == 3


def test_upsert_recalls_preserves_existing_action_number(
    db_session: Session,
    recalls_sample: dict[str, Any],
) -> None:
    raw = next(
        r for r in recalls_sample["results"] if r["NHTSACampaignNumber"] == "24V204000"
    )
    with_action = dict(raw, NHTSACampaignNumber="TEST24V204", NHTSAActionNumber="PE23011")
    without_action = dict(raw, NHTSACampaignNumber="TEST24V204")
    without_action.pop("NHTSAActionNumber", None)

    upsert_recalls(
        db_session,
        [normalize_recall(with_action, make=TEST_MAKE, model=TEST_MODEL, model_year=2022)],
    )
    db_session.commit()
    upsert_recalls(
        db_session,
        [normalize_recall(without_action, make=TEST_MAKE, model=TEST_MODEL, model_year=2023)],
    )
    db_session.commit()

    stored = db_session.get(Recall, "TEST24V204")
    assert stored is not None
    assert stored.action_number == "PE23011"


def test_load_vehicle_year_records_success_empty_and_error_sync_runs(
    db_session: Session,
    complaints_sample: dict[str, Any],
    complaints_empty_400: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        yr = request.url.params["modelYear"]
        if yr == "2020":
            return httpx.Response(400, json=complaints_empty_400)
        if yr == "2022":
            body = dict(
                complaints_sample,
                results=[dict(r, vin="FAKEVIN9999") for r in complaints_sample["results"]],
            )
            return httpx.Response(200, json=body)
        return httpx.Response(504, text="<html>504</html>")

    with NhtsaClient(
        transport=httpx.MockTransport(handler),
        max_retries=1,
        sleep_fn=lambda _: None,
    ) as client:
        r_empty = load_vehicle_year(
            db_session, client, source_type="complaint", make=TEST_MAKE, model=TEST_MODEL, model_year=2020
        )
        r_ok = load_vehicle_year(
            db_session, client, source_type="complaint", make=TEST_MAKE, model=TEST_MODEL, model_year=2022
        )
        r_err = load_vehicle_year(
            db_session, client, source_type="complaint", make=TEST_MAKE, model=TEST_MODEL, model_year=2023
        )

    assert r_empty.status == "empty" and r_empty.http_status == 400 and r_empty.record_count == 0
    assert r_ok.status == "success" and r_ok.record_count == 3
    assert r_err.status == "error" and r_err.http_status == 504

    # Latest successful sync for 2022 is still intact; 2023 logged only error
    runs = db_session.scalars(
        select(SyncRun).where(SyncRun.make == TEST_MAKE).order_by(SyncRun.model_year)
    ).all()
    assert [(r.model_year, r.status, r.record_count) for r in runs] == [
        (2020, "empty", 0),
        (2022, "success", 3),
        (2023, "error", 0),
    ]
