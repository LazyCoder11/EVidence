from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ev_finder.models import Complaint, Recall, RecallVehicle, SyncRun
from ev_finder.nhtsa_client import NhtsaApiError, NhtsaClient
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


def load_vehicle_year(
    session: Session,
    client: NhtsaClient,
    *,
    source_type: SourceType,
    make: str,
    model: str,
    model_year: int,
) -> LoadSummary:
    canon_make = make.strip().upper()
    canon_model = model.strip().upper()
    started_at = datetime.now(timezone.utc)

    try:
        if source_type == "complaint":
            fetched = client.fetch_complaints(
                make=canon_make, model=canon_model, model_year=model_year
            )
        else:
            fetched = client.fetch_recalls(
                make=canon_make, model=canon_model, model_year=model_year
            )
    except NhtsaApiError as exc:
        summary = LoadSummary(
            source_type=source_type,
            make=canon_make,
            model=canon_model,
            model_year=model_year,
            status="error",
            record_count=0,
            http_status=exc.status_code,
            error_message=str(exc),
        )
        _record_sync_run(
            session,
            summary=summary,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )
        session.commit()
        return summary

    if fetched.is_empty or not fetched.records:
        summary = LoadSummary(
            source_type=source_type,
            make=canon_make,
            model=canon_model,
            model_year=model_year,
            status="empty",
            record_count=0,
            http_status=fetched.http_status,
        )
        _record_sync_run(
            session,
            summary=summary,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )
        session.commit()
        return summary

    try:
        if source_type == "complaint":
            normalized_c = [
                normalize_complaint(
                    item, make=canon_make, model=canon_model, model_year=model_year
                )
                for item in fetched.records
            ]
            count = upsert_complaints(session, normalized_c)
        else:
            normalized_r = [
                normalize_recall(
                    item, make=canon_make, model=canon_model, model_year=model_year
                )
                for item in fetched.records
            ]
            count = upsert_recalls(session, normalized_r)
        summary = LoadSummary(
            source_type=source_type,
            make=canon_make,
            model=canon_model,
            model_year=model_year,
            status="success",
            record_count=count,
            http_status=fetched.http_status,
        )
        _record_sync_run(
            session,
            summary=summary,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )
        session.commit()
        return summary
    except Exception as exc:
        session.rollback()
        summary = LoadSummary(
            source_type=source_type,
            make=canon_make,
            model=canon_model,
            model_year=model_year,
            status="error",
            record_count=0,
            http_status=fetched.http_status,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        _record_sync_run(
            session,
            summary=summary,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )
        session.commit()
        return summary
