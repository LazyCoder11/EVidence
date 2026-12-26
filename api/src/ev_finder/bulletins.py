"""Loads NHTSA's service bulletin and investigation files.

The zips unpack to over 1 GB, so rows are read straight from the zip and only the
covered cars are kept.
"""

import io
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ev_finder.models import (
    Bulletin,
    BulletinVehicle,
    Investigation,
    InvestigationVehicle,
    SyncRun,
)
from ev_finder.privacy import fix_encoding
from ev_finder.schemas import split_components
from ev_finder.vehicles import VEHICLES, resolve_vehicle

_MAKES = tuple({v.make for v in VEHICLES})
UNKNOWN_YEAR = 9999


class FileFormatError(ValueError):
    """The file doesn't look the way we expect, so nothing was stored."""


@dataclass
class FileLoadResult:
    documents: int
    per_car: dict[str, int]
    skipped_unknown_year: int


@dataclass
class _Document:
    values: dict[str, Any]
    vehicles: set[tuple[str, str, int]] = field(default_factory=set)
    components: dict[str, None] = field(default_factory=dict)
    campaigns: dict[str, None] = field(default_factory=dict)


def _read_rows(path: Path, columns: int) -> Iterator[list[str]]:
    """Rows mentioning a covered brand, from the single text file inside a zip."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise FileFormatError(f"{path.name} should hold one file but holds {len(names)}.")
        with archive.open(names[0]) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="\n"):
                # Splitting is slow, and most of the millions of rows are other brands.
                if not any(make in line for make in _MAKES):
                    continue
                cells = line.rstrip("\r\n").split("\t")
                if len(cells) != columns:
                    raise FileFormatError(
                        f"{path.name} has {len(cells)} columns, expected {columns}. "
                        "NHTSA may have changed the layout."
                    )
                yield [c.strip() for c in cells]


def _date(raw: str) -> date | None:
    try:
        return datetime.strptime(raw, "%Y%m%d").date()
    except ValueError:
        return None


def _campaign(raw: str) -> str:
    """NHTSA writes the same recall as 24V204, 24V-204 or 24V204000."""
    number = raw.replace("-", "").upper()
    return f"{number}000" if len(number) == 6 else number


def _add_vehicle(doc: _Document, make: str, model: str, year: str) -> bool:
    vehicle = resolve_vehicle(make, model)
    assert vehicle is not None
    if not year.isdigit() or int(year) == UNKNOWN_YEAR:
        return False
    doc.vehicles.add((vehicle.make, vehicle.model, int(year)))
    return True


def _store(
    session: Session,
    documents: dict[str, _Document],
    *,
    source_type: str,
    table: type[Bulletin] | type[Investigation],
    links: type[BulletinVehicle] | type[InvestigationVehicle],
    key: str,
    skipped: int,
    started_at: datetime,
) -> FileLoadResult:
    documents = {k: d for k, d in documents.items() if d.vehicles}
    per_car_year = Counter(v for d in documents.values() for v in d.vehicles)
    per_car = {
        v.model: sum(any(car[:2] == (v.make, v.model) for car in d.vehicles)
                     for d in documents.values())
        for v in VEHICLES
    }

    previous = dict(
        session.execute(
            select(SyncRun.model, func.max(SyncRun.record_count))
            .where(SyncRun.source_type == source_type, SyncRun.status == "success")
            .group_by(SyncRun.model)
        ).all()
    )
    lost = [model for model, n in per_car.items() if n == 0 and previous.get(model)]
    if lost:
        raise FileFormatError(
            f"No {source_type} records for {', '.join(lost)}, but earlier loads had some. "
            "Check that every file was given. Nothing was changed."
        )

    if documents:
        rows = [{key: k, **d.values} for k, d in documents.items()]
        stmt = pg_insert(table).values(rows)
        session.execute(
            stmt.on_conflict_do_update(
                index_elements=[key],
                set_={c: stmt.excluded[c] for c in rows[0] if c != key} | {"synced_at": func.now()},
            )
        )
        link_key = getattr(links, key)
        session.execute(delete(links).where(link_key.in_(list(documents))))
        session.execute(
            pg_insert(links),
            [
                {key: k, "make": make, "model": model, "model_year": year}
                for k, d in documents.items()
                for make, model, year in sorted(d.vehicles)
            ],
        )

    finished_at = datetime.now(timezone.utc)
    for vehicle in VEHICLES:
        years = {y for make, model, y in per_car_year if (make, model) == (vehicle.make, vehicle.model)}
        for year in sorted(years | set(range(vehicle.first_year, finished_at.year + 1))):
            count = per_car_year[(vehicle.make, vehicle.model, year)]
            session.add(
                SyncRun(
                    source_type=source_type, make=vehicle.make, model=vehicle.model,
                    model_year=year, status="success" if count else "empty", record_count=count,
                    started_at=started_at, finished_at=finished_at,
                )
            )
    session.commit()
    return FileLoadResult(len(documents), per_car, skipped)


def load_bulletins(session: Session, paths: Sequence[Path]) -> FileLoadResult:
    """Load all bulletin files together, so totals always cover every period."""
    started_at = datetime.now(timezone.utc)
    documents: dict[str, _Document] = {}
    skipped = 0
    for path in paths:
        for c in _read_rows(path, 14):
            if resolve_vehicle(c[7], c[8]) is None:
                continue
            doc = documents.setdefault(
                c[0],
                _Document(
                    {
                        "document_id": c[3],
                        "communication_type": c[6],
                        "communication_date": _date(c[4]),
                        "added_date": _date(c[2]),
                        "campaign_id": c[5] or None,
                        "summary": fix_encoding(c[13]).strip(),
                    }
                ),
            )
            skipped += not _add_vehicle(doc, c[7], c[8], c[9])
            doc.components.update(dict.fromkeys(split_components(c[10])))
    for doc in documents.values():
        doc.values["components"] = list(doc.components)
    return _store(
        session, documents, source_type="bulletin", table=Bulletin, links=BulletinVehicle,
        key="nhtsa_id", skipped=skipped, started_at=started_at,
    )


def load_investigations(session: Session, path: Path) -> FileLoadResult:
    started_at = datetime.now(timezone.utc)
    documents: dict[str, _Document] = {}
    skipped = 0
    for c in _read_rows(path, 11):
        if resolve_vehicle(c[1], c[2]) is None:
            continue
        doc = documents.setdefault(
            c[0],
            _Document(
                {
                    "manufacturer": c[5],
                    "opened_date": _date(c[6]),
                    "closed_date": _date(c[7]),
                    "subject": fix_encoding(c[9]).strip(),
                    "summary": fix_encoding(c[10]).strip(),
                }
            ),
        )
        skipped += not _add_vehicle(doc, c[1], c[2], c[3])
        doc.components.setdefault(c[4].upper())
        if c[8]:
            doc.campaigns.setdefault(_campaign(c[8]))
    for doc in documents.values():
        doc.values["components"] = [c for c in doc.components if c]
        doc.values["campaign_numbers"] = list(doc.campaigns)
    return _store(
        session, documents, source_type="investigation", table=Investigation,
        links=InvestigationVehicle, key="action_number", skipped=skipped, started_at=started_at,
    )
