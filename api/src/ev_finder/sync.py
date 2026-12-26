"""Keeps complaints and recalls for the covered cars up to date."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

from sqlalchemy import text
from sqlalchemy.orm import Session

from ev_finder.loader import LoadSummary, SourceType, fetch_vehicle_year, store_vehicle_year
from ev_finder.nhtsa_client import FetchResult, NhtsaApiError, NhtsaClient
from ev_finder.vehicles import Vehicle, resolve_vehicle

# NHTSA is slow, so ask a few things at once without hammering it.
_PARALLEL_REQUESTS = 4
SOURCES: tuple[SourceType, ...] = ("complaint", "recall")


def _find_names(
    client: NhtsaClient, make: str, year: int, source: SourceType
) -> list[str] | NhtsaApiError:
    try:
        return client.fetch_model_names(make=make, model_year=year, source_type=source)
    except NhtsaApiError as exc:
        return exc


def sync_cars(
    session_factory: Callable[[], Session],
    client: NhtsaClient,
    vehicles: Sequence[Vehicle],
    *,
    years: Sequence[int] | None = None,
    on_result: Callable[[LoadSummary], None] = lambda _: None,
) -> list[LoadSummary]:
    """Load every record NHTSA files under any of its names for each car.

    Requests run in parallel; database writes happen one at a time, because cars
    share recalls.
    """
    jobs = [
        (vehicle, year, source)
        for vehicle in vehicles
        for year in years or range(vehicle.first_year, date.today().year + 2)
        for source in SOURCES
        if year >= vehicle.first_year
    ]
    with ThreadPoolExecutor(_PARALLEL_REQUESTS) as pool:
        lookups = list(dict.fromkeys((v.make, year, source) for v, year, source in jobs))
        names = dict(zip(lookups, pool.map(lambda j: _find_names(client, *j), lookups)))

        def _fetch(job: tuple[Vehicle, int, SourceType]) -> FetchResult | NhtsaApiError:
            vehicle, year, source = job
            listed = names[(vehicle.make, year, source)]
            if isinstance(listed, NhtsaApiError):
                return listed
            ours = [n for n in listed if resolve_vehicle(vehicle.make, n) == vehicle]
            return fetch_vehicle_year(
                client,
                source_type=source,
                make=vehicle.make,
                nhtsa_models=list(dict.fromkeys([vehicle.model, *ours])),
                model_year=year,
            )

        results = []
        for (vehicle, year, source), fetched in zip(jobs, pool.map(_fetch, jobs)):
            with session_factory() as session:
                result = store_vehicle_year(
                    session,
                    fetched,
                    source_type=source,
                    make=vehicle.make,
                    model=vehicle.model,
                    model_year=year,
                )
            results.append(result)
            on_result(result)
    return results


@dataclass(frozen=True)
class CoverageRow:
    source_type: str
    make: str
    model: str
    model_year: int
    status: str
    reported: int
    stored: int

    @property
    def ok(self) -> bool:
        return self.status != "error" and self.reported == self.stored


def coverage_rows(session: Session) -> list[CoverageRow]:
    """Compare what NHTSA returned in the latest run with what the database holds."""
    rows = session.execute(
        text(
            """
            WITH latest AS (
                SELECT DISTINCT ON (source_type, make, model, model_year)
                       source_type, make, model, model_year, status, record_count
                FROM sync_runs
                ORDER BY source_type, make, model, model_year, finished_at DESC, id DESC
            ),
            stored AS (
                SELECT 'complaint' AS source_type, make, model, model_year, COUNT(*) AS n
                FROM complaints GROUP BY make, model, model_year
                UNION ALL
                SELECT 'recall', make, model, model_year, COUNT(*)
                FROM recall_vehicles GROUP BY make, model, model_year
                UNION ALL
                SELECT 'bulletin', make, model, model_year, COUNT(*)
                FROM bulletin_vehicles GROUP BY make, model, model_year
                UNION ALL
                SELECT 'investigation', make, model, model_year, COUNT(*)
                FROM investigation_vehicles GROUP BY make, model, model_year
            )
            SELECT l.source_type, l.make, l.model, l.model_year, l.status,
                   l.record_count AS reported, COALESCE(s.n, 0) AS stored
            FROM latest l
            LEFT JOIN stored s USING (source_type, make, model, model_year)
            ORDER BY l.source_type, l.make, l.model, l.model_year
            """
        )
    ).mappings()
    return [CoverageRow(**r) for r in rows]
