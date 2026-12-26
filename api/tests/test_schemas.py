from datetime import date
from typing import Any

import pytest

from ev_finder.config import normalize_database_url
from ev_finder.schemas import (
    assert_no_vin,
    normalize_complaint,
    normalize_recall,
    parse_ddmmyyyy,
    parse_mmddyyyy,
    split_components,
    strip_vin,
)


def test_normalize_database_url_psycopg_and_pooler() -> None:
    raw = (
        "postgresql://user:pass@ep-demo-pooler.us-east-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require"
    )
    normalized = normalize_database_url(raw)
    assert normalized.startswith("postgresql+psycopg://")
    assert "sslmode=require" in normalized
    assert "channel_binding" not in normalized

    direct = (
        "postgresql://user:pass@ep-demo.us-east-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require"
    )
    assert "channel_binding=require" in normalize_database_url(direct)


def test_date_parsers_do_not_swap_formats() -> None:
    # Complaints use MM/DD/YYYY
    assert parse_mmddyyyy("12/08/2026") == date(2026, 12, 8)
    assert parse_mmddyyyy("15/03/2024") is None

    # Recalls use DD/MM/YYYY
    assert parse_ddmmyyyy("15/03/2024") == date(2024, 3, 15)
    assert parse_ddmmyyyy("03/07/2026") == date(2026, 7, 3)
    assert parse_ddmmyyyy("11/04/2025") == date(2025, 4, 11)
    assert parse_ddmmyyyy("01/02/2024") == date(2024, 2, 1)


def test_split_components_trims_uppercases_and_dedupes() -> None:
    assert split_components("ELECTRICAL SYSTEM, power train , electrical system, ") == [
        "ELECTRICAL SYSTEM",
        "POWER TRAIN",
    ]
    assert split_components("") == []


def test_strip_vin_removes_nested_and_mixed_case_keys() -> None:
    payload = {
        "odiNumber": 1,
        "vin": "FAKEVIN0000",
        "nested": [{"VIN": "ANOTHERFAKE", "keep": True}],
    }
    cleaned = strip_vin(payload)
    assert "vin" not in cleaned
    assert cleaned["nested"] == [{"keep": True}]
    # Original input is not mutated
    assert "vin" in payload

    with pytest.raises(ValueError, match="Forbidden key"):
        assert_no_vin({"nested": [{"Vin": "LEAK"}]})


def test_normalize_complaint_fixture_and_sentinel_date(
    complaints_sample: dict[str, Any],
) -> None:
    rows = complaints_sample["results"]
    first = dict(rows[0], vin="FAKEVIN1234")
    norm = normalize_complaint(first, make="Hyundai", model="Ioniq 5", model_year=2022)

    assert norm.make == "HYUNDAI"
    assert norm.model == "IONIQ 5"
    assert norm.model_year == 2022
    assert len(norm.components) >= 2
    assert "vin" not in norm.raw_json
    assert "VIN" not in {k.upper() for k in norm.raw_json}
    assert any(ord(c) > 127 for c in norm.summary)

    # Sentinel dateOfIncident (12/31/1969) becomes None with raw value preserved
    sentinel = dict(rows[2], vin=None)
    norm_sentinel = normalize_complaint(
        sentinel, make="HYUNDAI", model="IONIQ 5", model_year=2023
    )
    assert norm_sentinel.date_of_incident is None
    assert norm_sentinel.date_incident_raw == "12/31/1969"
    assert norm_sentinel.date_filed is not None
    assert "vin" not in norm_sentinel.raw_json


def test_normalize_complaint_future_incident_date_rejected(
    complaints_sample: dict[str, Any],
) -> None:
    item = dict(
        complaints_sample["results"][0],
        dateOfIncident="12/30/2026",
        dateComplaintFiled="12/01/2026",
    )
    norm = normalize_complaint(item, make="HYUNDAI", model="IONIQ 5", model_year=2022)
    assert norm.date_of_incident is None
    assert norm.date_incident_raw == "12/30/2026"
    assert norm.date_filed == date(2026, 12, 1)


def test_normalize_recall_fixture_dates_and_flags(
    recalls_sample: dict[str, Any],
) -> None:
    by_camp = {r["NHTSACampaignNumber"]: r for r in recalls_sample["results"]}

    r_24v204 = normalize_recall(
        by_camp["24V204000"], make="HYUNDAI", model="IONIQ 5", model_year=2022
    )
    assert r_24v204.action_number == "PE23011"
    assert r_24v204.report_received_date == date(2024, 3, 15)
    assert r_24v204.park_outside is False

    r_26v432 = normalize_recall(
        by_camp["26V432000"], make="HYUNDAI", model="IONIQ 5", model_year=2024
    )
    assert r_26v432.action_number is None
    assert r_26v432.notes is None
    assert r_26v432.report_received_date == date(2026, 7, 3)
    assert r_26v432.park_outside is True

    r_25v235 = normalize_recall(
        by_camp["25V235000"], make="HYUNDAI", model="IONIQ 5", model_year=2025
    )
    assert r_25v235.report_received_date == date(2025, 4, 11)
    assert r_25v235.ota_update is True
