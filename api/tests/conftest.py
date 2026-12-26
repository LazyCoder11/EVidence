import json
import os
import shutil
import tempfile
from collections.abc import Generator
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

# Tests must never reach the live database or the paid/limited AI service, so the
# values from .env are overridden before any application code reads them.
os.environ["DATABASE_URL"] = "postgresql://tests-must-use-the-test-database@127.0.0.1:1/none"
os.environ["GROQ_API_KEY"] = ""

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from ev_finder.config import normalize_database_url
from ev_finder.db import make_engine, make_session_factory
from ev_finder.models import Complaint, Recall, RecallVehicle, SyncRun

API_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).parent / "fixtures"
SYNCED_AT = datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc)


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def complaints_sample() -> dict[str, Any]:
    return load_fixture("complaints_ioniq5_sample.json")


@pytest.fixture
def recalls_sample() -> dict[str, Any]:
    return load_fixture("recalls_ioniq5_sample.json")


@pytest.fixture
def complaints_empty_400() -> dict[str, Any]:
    return load_fixture("complaints_empty_400.json")


@pytest.fixture
def recalls_empty_400() -> dict[str, Any]:
    return load_fixture("recalls_empty_400.json")


@pytest.fixture(scope="session")
def db_engine() -> Generator[Engine, None, None]:
    """A private Postgres, built with the real migrations.

    Set TEST_DATABASE_URL to use another *empty, disposable* database instead:
    its tables are cleared before every test.
    """
    from alembic import command
    from alembic.config import Config

    server = None
    data_dir: Path | None = None
    url = os.environ.get("TEST_DATABASE_URL", "")
    if not url:
        import pixeltable_pgserver

        data_dir = Path(tempfile.mkdtemp(prefix="evidence_test_"))
        server = pixeltable_pgserver.get_server(data_dir, cleanup_mode="stop")
        url = server.get_uri()

    os.environ["DATABASE_URL"] = url
    cfg = Config(str(API_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_ROOT / "alembic"))
    engine = make_engine(normalize_database_url(url))
    try:
        command.upgrade(cfg, "head")
        yield engine
    finally:
        engine.dispose()
        if server is not None:
            server.cleanup()
        if data_dir is not None:
            shutil.rmtree(data_dir, ignore_errors=True)


@pytest.fixture
def clean_db(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE complaints, recall_vehicles, recalls, sync_runs, ev_documents, "
                "bulletins, bulletin_vehicles, investigations, investigation_vehicles "
                "RESTART IDENTITY"
            )
        )
    return db_engine


@pytest.fixture
def db_session(clean_db: Engine) -> Generator[Session, None, None]:
    with make_session_factory(clean_db)() as session:
        yield session


def _complaint(odi: int, make: str, model: str, year: int, comps: list[str], summary: str,
               **flags: bool) -> Complaint:
    return Complaint(
        odi_number=odi, make=make, model=model, model_year=year,
        raw_components=",".join(comps), components=comps,
        date_filed=date(2024, 5, 1), summary=summary, raw_json={}, **flags,
    )


# Wording copied from the public NHTSA records these numbers belong to (shortened).
_RECALLS: list[tuple[str, str, str, list[int], date, str, str, str, bool]] = [
    ("24V868000", "HYUNDAI", "IONIQ 5", [2022, 2023, 2024], date(2024, 11, 18),
     "ELECTRICAL SYSTEM:12V/24V/48V BATTERY",
     "Hyundai is recalling certain 2022-2024 IONIQ 5 vehicles. The Integrated Charging Control "
     "Unit (ICCU) may become damaged and stop charging the 12-volt battery. This recall expands "
     "and replaces previous recall number 24V-204.",
     "Dealers will inspect and replace the ICCU and its fuse, as necessary. Vehicles previously "
     "repaired under recall 24V-204 will need to have the new remedy completed.", False),
    ("24V204000", "HYUNDAI", "IONIQ 5", [2022, 2023, 2024], date(2024, 3, 15),
     "ELECTRICAL SYSTEM:12V/24V/48V BATTERY",
     "Hyundai is recalling certain 2022-2024 IONIQ 5 vehicles. The ICCU may become damaged.",
     "This recall is replaced by NHTSA recall number 24V-868. Dealers will inspect and replace "
     "the ICCU.", False),
    ("22V324000", "HYUNDAI", "IONIQ 5", [2022], date(2022, 5, 11),
     "PARKING BRAKE:ELECTRICAL:CONTROL MODULE:SOFTWARE",
     "Hyundai is recalling certain 2022 Ioniq 5 vehicles. A software error in the Shifter Control "
     "Unit may disengage the parking mechanism.",
     "Dealers will update the Shifter Control Unit software, free of charge.", False),
    ("26V432000", "HYUNDAI", "IONIQ 5", [2023, 2024], date(2026, 7, 3),
     "ELECTRICAL SYSTEM:PROPULSION SYSTEM:TRACTION BATTERY",
     "Hyundai is recalling certain 2023-2024 Ioniq 5 vehicles. The high voltage battery cells may "
     "contain misaligned electrodes.",
     "Owners are advised to park outside and away from structures. Dealers will replace the high "
     "voltage battery system assembly, free of charge.", True),
    ("25V482000", "HYUNDAI", "IONIQ 5", [2025], date(2025, 7, 24),
     "ELECTRICAL SYSTEM:PROPULSION SYSTEM:TRACTION BATTERY",
     "Hyundai is recalling certain 2025 IONIQ 5 vehicles. The high voltage battery system may "
     "contain an improper weld.",
     "Dealers will inspect and repair the high voltage battery system.", True),
    ("25V235000", "HYUNDAI", "IONIQ 5", [2025], date(2025, 4, 11),
     "SERVICE BRAKES, HYDRAULIC:POWER ASSIST:ELECTRIC:CONTROL MODULE:SOFTWARE",
     'Hyundai is recalling certain 2025 Hyundai IONIQ 5 "N" vehicles equipped with left-foot '
     "braking (LFB). Software may cause reduced braking performance.",
     "Owners are advised not to use the LFB feature. This recall replaces NHTSA recall number "
     "25V-065.", False),
    ("25V065000", "HYUNDAI", "IONIQ 5", [2025], date(2025, 2, 5),
     "SERVICE BRAKES, HYDRAULIC:POWER ASSIST:ELECTRIC:CONTROL MODULE:SOFTWARE",
     'Hyundai is recalling certain 2025 Hyundai IONIQ 5 "N" vehicles equipped with a left-foot '
     "braking (LFB) feature.",
     "This recall is replaced by NHTSA recall number 25V-235.", False),
    ("22V235000", "TESLA", "MODEL 3", [2021, 2022], date(2022, 4, 12),
     "ELECTRICAL SYSTEM:SOFTWARE",
     "Tesla is recalling certain vehicles. The Boombox function may obscure the pedestrian "
     "warning. Note: This recall supersedes recall 22V-063.",
     "Tesla will perform an over-the-air (OTA) software update.", False),
    ("22V063000", "TESLA", "MODEL 3", [2021, 2022], date(2022, 2, 4),
     "ELECTRICAL SYSTEM:SOFTWARE",
     "Tesla is recalling certain vehicles. Note: This recall has been superseded by Recall "
     "22V-235.",
     "Tesla will perform an over-the-air (OTA) software update.", False),
]


@pytest.fixture
def seeded_db(clean_db: Engine) -> Engine:
    """A small, fixed set of records, so expected totals never drift with live data."""
    with make_session_factory(clean_db)() as s:
        s.add_all([
            _complaint(11572251, "HYUNDAI", "IONIQ 5", 2022, ["ELECTRICAL SYSTEM"],
                       "Lost all power on the highway. Dealer said the ICCU failed."),
            _complaint(11783423, "HYUNDAI", "IONIQ 5", 2022, ["STEERING", "ELECTRICAL SYSTEM"],
                       "All controls on the steering wheel were unlit and not functioning."),
            _complaint(11738416, "HYUNDAI", "IONIQ 5", 2023, ["ELECTRICAL SYSTEM"],
                       "ICCU died a second time and the car was hit from behind.", crash=True),
            _complaint(11700001, "HYUNDAI", "IONIQ 5 N", 2025, ["SERVICE BRAKES"],
                       "Braking felt weak with left-foot braking on."),
            _complaint(11452626, "TESLA", "MODEL 3", 2022, ["FORWARD COLLISION AVOIDANCE"],
                       "Sudden braking while on Autopilot."),
        ])
        for num, make, model, years, filed, comp, summary, remedy, outside in _RECALLS:
            s.add(Recall(
                campaign_number=num, component=comp, report_received_date=filed, summary=summary,
                consequence="Increased risk of a crash.", remedy=remedy, park_outside=outside,
                raw_json={},
            ))
            s.flush()
            s.add_all(RecallVehicle(campaign_number=num, make=make, model=model, model_year=y)
                      for y in years)
        for make, model, years in [
            ("HYUNDAI", "IONIQ 5", range(2022, 2026)),
            ("HYUNDAI", "IONIQ 5 N", [2025]),
            ("TESLA", "MODEL 3", range(2020, 2026)),
        ]:
            for y in years:
                for src in ("complaint", "recall"):
                    s.add(SyncRun(source_type=src, make=make, model=model, model_year=y,
                                  status="success", record_count=1, http_status=200,
                                  started_at=SYNCED_AT, finished_at=SYNCED_AT))
        s.commit()
    return clean_db


@pytest.fixture
def seeded_session(seeded_db: Engine) -> Generator[Session, None, None]:
    with make_session_factory(seeded_db)() as session:
        yield session
