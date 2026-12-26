from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, func, select

from ev_finder.db import make_session_factory
from ev_finder.models import Complaint, SyncRun
from ev_finder.nhtsa_client import NhtsaClient
from ev_finder.sync import coverage_rows, sync_cars
from ev_finder.vehicles import resolve_vehicle

MODEL_3 = resolve_vehicle("TESLA", "MODEL 3")
ALIAS = "MODEL 3 (ALL VARIANTS)"


def _complaint(odi: int) -> dict[str, Any]:
    return {"odiNumber": odi, "components": "STEERING", "summary": f"Complaint {odi}",
            "dateComplaintFiled": "01/02/2026"}


class FakeNhtsa:
    """Answers like api.nhtsa.gov. `complaints` maps an NHTSA model name to records."""

    def __init__(self, complaints: dict[str, list[dict[str, Any]]], *, broken: str = "") -> None:
        self.complaints, self.broken = complaints, broken

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if self.broken and self.broken in path:
            return httpx.Response(504, text="timeout")
        if path.endswith("/models"):
            names = [*self.complaints, "MODEL Y (ALL VARIANTS)"]
            return httpx.Response(200, json={"count": len(names), "results": [
                {"modelYear": params["modelYear"], "make": "TESLA", "model": n}
                for n in names for _ in range(2)]})
        if "complaints" in path:
            found = self.complaints.get(params["model"], [])
            return httpx.Response(200 if found else 400,
                                  json={"count": len(found), "results": found})
        return httpx.Response(400, json={"Count": 0, "results": []})


def _sync(engine: Engine, fake: FakeNhtsa) -> list[Any]:
    with NhtsaClient(transport=httpx.MockTransport(fake), max_retries=0) as client:
        return sync_cars(make_session_factory(engine), client, [MODEL_3], years=[2025])


def _by_source(results: list[Any]) -> dict[str, Any]:
    return {r.source_type: r for r in results}


def test_records_under_every_nhtsa_name_are_stored_as_one_car(clean_db: Engine) -> None:
    fake = FakeNhtsa({"MODEL 3": [_complaint(1)], ALIAS: [_complaint(1), _complaint(2)]})
    res = _by_source(_sync(clean_db, fake))
    assert (res["complaint"].status, res["complaint"].record_count) == ("success", 2)
    assert res["recall"].status == "empty"
    with make_session_factory(clean_db)() as s:
        assert s.execute(select(Complaint.model, Complaint.odi_number)
                         .order_by(Complaint.odi_number)).all() == [("MODEL 3", 1), ("MODEL 3", 2)]


def test_unexpected_zero_is_an_error_and_keeps_the_old_sync_date(clean_db: Engine) -> None:
    _sync(clean_db, FakeNhtsa({ALIAS: [_complaint(1)]}))
    res = _by_source(_sync(clean_db, FakeNhtsa({})))["complaint"]
    assert res.status == "error" and "0 records" in res.error_message
    with make_session_factory(clean_db)() as s:
        assert s.scalar(select(func.count()).select_from(Complaint)) == 1
        good = s.scalars(select(SyncRun).where(SyncRun.source_type == "complaint",
                                               SyncRun.status != "error")).all()
        assert len(good) == 1


def test_large_drop_is_stored_with_a_warning(clean_db: Engine) -> None:
    _sync(clean_db, FakeNhtsa({ALIAS: [_complaint(n) for n in range(1, 11)]}))
    res = _by_source(_sync(clean_db, FakeNhtsa({ALIAS: [_complaint(1)]})))["complaint"]
    assert res.status == "success" and "10" in res.warning


@pytest.mark.parametrize("broken", ["/models", "/complaints"])
def test_nothing_is_called_empty_when_nhtsa_fails(clean_db: Engine, broken: str) -> None:
    res = _by_source(_sync(clean_db, FakeNhtsa({ALIAS: [_complaint(1)]}, broken=broken)))
    assert res["complaint"].status == "error"


def test_coverage_compares_the_database_with_nhtsa(clean_db: Engine) -> None:
    _sync(clean_db, FakeNhtsa({ALIAS: [_complaint(1), _complaint(2)]}))
    with make_session_factory(clean_db)() as s:
        row = next(r for r in coverage_rows(s) if r.source_type == "complaint")
        assert (row.model, row.model_year, row.reported, row.stored, row.ok) == ("MODEL 3", 2025, 2, 2, True)
        s.query(Complaint).filter_by(odi_number=2).delete()
        assert next(r for r in coverage_rows(s) if r.source_type == "complaint").ok is False
