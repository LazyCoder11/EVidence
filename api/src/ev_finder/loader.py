from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ev_finder.models import Complaint, Recall, RecallVehicle, SyncRun
from ev_finder.nhtsa_client import FetchResult, NhtsaApiError, NhtsaClient
from ev_finder.schemas import (
    NormalizedComplaint,
    NormalizedRecall,
    normalize_complaint,
    normalize_recall,
)

SourceType = Literal["complaint", "recall"]


@dataclass(frozen=True)
class LoadSummary:
    source_type: SourceType
    make: str
    model: str
    model_year: int
    status: Literal["success", "empty", "error"]
    record_count: int
    http_status: int | None
    error_message: str | None = None
    # Stored, but worth a look
    warning: str | None = None


def upsert_complaints(session: Session, rows: list[NormalizedComplaint]) -> int:
    if not rows:
        return 0
    deduped: dict[tuple[int, str, str, int], NormalizedComplaint] = {}
    for row in rows:
        deduped[(row.odi_number, row.make, row.model, row.model_year)] = row

    values = [
        {
            "source_type": row.source_type,
            "odi_number": row.odi_number,
            "make": row.make,
            "model": row.model,
            "model_year": row.model_year,
            "manufacturer": row.manufacturer,
            "raw_components": row.raw_components,
            "components": row.components,
            "date_of_incident": row.date_of_incident,
            "date_filed": row.date_filed,
            "date_incident_raw": row.date_incident_raw,
            "crash": row.crash,
            "fire": row.fire,
            "injuries": row.injuries,
            "deaths": row.deaths,
            "summary": row.summary,
            "raw_json": row.raw_json,
        }
        for row in deduped.values()
    ]

    stmt = pg_insert(Complaint).values(values)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_complaints_odi_vehicle",
        set_={
            "manufacturer": stmt.excluded.manufacturer,
            "raw_components": stmt.excluded.raw_components,
            "components": stmt.excluded.components,
            "date_of_incident": stmt.excluded.date_of_incident,
            "date_filed": stmt.excluded.date_filed,
            "date_incident_raw": stmt.excluded.date_incident_raw,
            "crash": stmt.excluded.crash,
            "fire": stmt.excluded.fire,
            "injuries": stmt.excluded.injuries,
            "deaths": stmt.excluded.deaths,
            "summary": stmt.excluded.summary,
            "raw_json": stmt.excluded.raw_json,
            "synced_at": func.now(),
        },
    )
    session.execute(stmt)
    return len(values)


def upsert_recalls(session: Session, rows: list[NormalizedRecall]) -> int:
    if not rows:
        return 0
    deduped_campaigns: dict[str, NormalizedRecall] = {}
    deduped_links: dict[tuple[str, str, str, int], NormalizedRecall] = {}
    for row in rows:
        deduped_campaigns[row.campaign_number] = row
        deduped_links[(row.campaign_number, row.make, row.model, row.model_year)] = row

    recall_values = [
        {
            "campaign_number": row.campaign_number,
            "source_type": row.source_type,
            "action_number": row.action_number,
            "manufacturer": row.manufacturer,
            "component": row.component,
            "report_received_date": row.report_received_date,
            "summary": row.summary,
            "consequence": row.consequence,
            "remedy": row.remedy,
            "notes": row.notes,
            "park_it": row.park_it,
            "park_outside": row.park_outside,
            "ota_update": row.ota_update,
            "raw_json": row.raw_json,
        }
        for row in deduped_campaigns.values()
    ]
    recall_stmt = pg_insert(Recall).values(recall_values)
    recall_stmt = recall_stmt.on_conflict_do_update(
        index_elements=[Recall.campaign_number],
        set_={
            "action_number": func.coalesce(
                recall_stmt.excluded.action_number, Recall.action_number
            ),
            "manufacturer": recall_stmt.excluded.manufacturer,
            "component": recall_stmt.excluded.component,
            "report_received_date": recall_stmt.excluded.report_received_date,
            "summary": recall_stmt.excluded.summary,
            "consequence": recall_stmt.excluded.consequence,
            "remedy": recall_stmt.excluded.remedy,
            "notes": recall_stmt.excluded.notes,
            "park_it": recall_stmt.excluded.park_it,
            "park_outside": recall_stmt.excluded.park_outside,
            "ota_update": recall_stmt.excluded.ota_update,
            "raw_json": recall_stmt.excluded.raw_json,
            "synced_at": func.now(),
        },
    )
    session.execute(recall_stmt)

    link_values = [
        {
            "campaign_number": row.campaign_number,
            "make": row.make,
            "model": row.model,
            "model_year": row.model_year,
        }
        for row in deduped_links.values()
    ]
    link_stmt = pg_insert(RecallVehicle).values(link_values)
    link_stmt = link_stmt.on_conflict_do_update(
        index_elements=[
            RecallVehicle.campaign_number,
            RecallVehicle.make,
            RecallVehicle.model,
            RecallVehicle.model_year,
        ],
        set_={"synced_at": func.now()},
    )
    session.execute(link_stmt)
    return len(link_values)


def _record_sync_run(
    session: Session,
    *,
    summary: LoadSummary,
    started_at: datetime,
    finished_at: datetime,
) -> None:
    session.add(
        SyncRun(
            source_type=summary.source_type,
            make=summary.make,
            model=summary.model,
            model_year=summary.model_year,
            status=summary.status,
            record_count=summary.record_count,
            http_status=summary.http_status,
            error_message=summary.error_message,
            started_at=started_at,
            finished_at=finished_at,
        )
    )


def fetch_vehicle_year(
    client: NhtsaClient,
    *,
    source_type: SourceType,
    make: str,
    nhtsa_models: Sequence[str],
    model_year: int,
) -> FetchResult | NhtsaApiError:
    """Records under every given NHTSA name. One failure fails all, so totals stay honest."""
    fetch = client.fetch_complaints if source_type == "complaint" else client.fetch_recalls
    try:
        results = [fetch(make=make, model=name, model_year=model_year) for name in nhtsa_models]
    except NhtsaApiError as exc:
        return exc
    records = [record for result in results for record in result.records]
    return FetchResult(
        records=records,
        http_status=200 if records else results[-1].http_status,
        is_empty=not records,
    )


def store_vehicle_year(
    session: Session,
    fetched: FetchResult | NhtsaApiError,
    *,
    source_type: SourceType,
    make: str,
    model: str,
    model_year: int,
) -> LoadSummary:
    started_at = datetime.now(timezone.utc)

    def _finish(status: Literal["success", "empty", "error"], count: int = 0,
                error: str | None = None, warning: str | None = None) -> LoadSummary:
        summary = LoadSummary(
            source_type=source_type,
            make=make,
            model=model,
            model_year=model_year,
            status=status,
            record_count=count,
            http_status=(
                fetched.status_code if isinstance(fetched, NhtsaApiError) else fetched.http_status
            ),
            error_message=error,
            warning=warning,
        )
        _record_sync_run(
            session,
            summary=summary,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )
        session.commit()
        return summary

    if isinstance(fetched, NhtsaApiError):
        return _finish("error", error=str(fetched))

    previous = session.scalar(
        select(SyncRun.record_count)
        .where(
            SyncRun.source_type == source_type,
            SyncRun.make == make,
            SyncRun.model == model,
            SyncRun.model_year == model_year,
            SyncRun.status != "error",
        )
        .order_by(SyncRun.finished_at.desc(), SyncRun.id.desc())
        .limit(1)
    ) or 0
    if not fetched.records:
        if previous:
            return _finish(
                "error", error=f"NHTSA returned 0 records but had {previous} last time."
            )
        return _finish("empty")

    try:
        if source_type == "complaint":
            count = upsert_complaints(
                session,
                [
                    normalize_complaint(r, make=make, model=model, model_year=model_year)
                    for r in fetched.records
                ],
            )
        else:
            count = upsert_recalls(
                session,
                [
                    normalize_recall(r, make=make, model=model, model_year=model_year)
                    for r in fetched.records
                ],
            )
    except Exception as exc:
        session.rollback()
        # The full message can quote complaint text, so keep only its kind.
        return _finish("error", error=f"Could not store records: {type(exc).__name__}")
    warning = (
        f"NHTSA returned {count} records but had {previous} last time."
        if count * 2 < previous
        else None
    )
    return _finish("success", count, warning=warning)


def load_vehicle_year(
    session: Session,
    client: NhtsaClient,
    *,
    source_type: SourceType,
    make: str,
    model: str,
    model_year: int,
) -> LoadSummary:
    make, model = make.strip().upper(), model.strip().upper()
    fetched = fetch_vehicle_year(
        client, source_type=source_type, make=make, nhtsa_models=[model], model_year=model_year
    )
    return store_vehicle_year(
        session, fetched, source_type=source_type, make=make, model=model, model_year=model_year
    )
