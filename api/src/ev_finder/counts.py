from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ev_finder.citations import COUNTS_DISCLAIMER
from ev_finder.vehicles import resolve_vehicle


@dataclass(frozen=True)
class YearCountRow:
    model_year: int
    complaint_count: int
    crash_count: int
    fire_count: int
    recall_count: int


@dataclass(frozen=True)
class CountResult:
    make: str
    model: str
    model_year: int | None
    component_filter: str | None
    keyword_filter: str | None
    rows: list[YearCountRow]
    total_complaints: int
    total_crashes: int
    total_fires: int
    total_distinct_recalls: int
    last_synced_at: datetime | None
    disclaimer: str = COUNTS_DISCLAIMER
    scope_note: str = ""
    # Filed under the main model without naming this variant, so not in the totals
    possible_recalls: int = 0


def get_vehicle_last_synced_at(
    session: Session,
    *,
    make: str,
    model: str,
    model_year: int | None = None,
    source_type: str | None = None,
) -> datetime | None:
    where = ["make = :make", "model = :model", "status IN ('success', 'empty')"]
    params: dict[str, Any] = {
        "make": make.strip().upper(),
        "model": model.strip().upper(),
    }
    if model_year is not None:
        where.append("model_year = :model_year")
        params["model_year"] = int(model_year)
    if source_type is not None:
        where.append("source_type = :source_type")
        params["source_type"] = source_type
    else:
        where.append("source_type IN ('complaint', 'recall')")
    return session.execute(
        text(f"SELECT MAX(finished_at) FROM sync_runs WHERE {' AND '.join(where)}"),
        params,
    ).scalar()


def count_by_year(
    session: Session,
    *,
    make: str,
    model: str,
    model_year: int | None = None,
    component: str | None = None,
    keyword: str | None = None,
) -> CountResult:
    """Fixed, parameterized SQL counts by model year. Never LLM-generated SQL."""
    canon_make = make.strip().upper()
    canon_model = model.strip().upper()
    comp_filter = component.strip() if component and component.strip() else None
    kw_filter = keyword.strip() if keyword and keyword.strip() else None

    c_where = ["make = :make", "model = :model"]
    c_params: dict[str, Any] = {"make": canon_make, "model": canon_model}
    if model_year is not None:
        c_where.append("model_year = :model_year")
        c_params["model_year"] = int(model_year)
    if comp_filter is not None:
        c_where.append(
            "EXISTS (SELECT 1 FROM unnest(components) AS comp WHERE comp ILIKE :comp_pat)"
        )
        c_params["comp_pat"] = f"%{comp_filter}%"
    if kw_filter is not None:
        c_where.append("summary ILIKE :kw_pat")
        c_params["kw_pat"] = f"%{kw_filter}%"

    c_where_sql = " AND ".join(c_where)
    complaint_rows = session.execute(
        text(
            f"""
            SELECT
                model_year,
                COUNT(DISTINCT odi_number) AS complaint_count,
                COUNT(DISTINCT odi_number) FILTER (WHERE crash) AS crash_count,
                COUNT(DISTINCT odi_number) FILTER (WHERE fire) AS fire_count
            FROM complaints
            WHERE {c_where_sql}
            GROUP BY model_year
            ORDER BY model_year ASC
            """
        ),
        c_params,
    ).mappings().all()

    totals_row = session.execute(
        text(
            f"""
            SELECT
                COUNT(DISTINCT odi_number) AS total_complaints,
                COUNT(DISTINCT odi_number) FILTER (WHERE crash) AS total_crashes,
                COUNT(DISTINCT odi_number) FILTER (WHERE fire) AS total_fires
            FROM complaints
            WHERE {c_where_sql}
            """
        ),
        c_params,
    ).mappings().one()

    vehicle = resolve_vehicle(canon_make, canon_model)
    family = vehicle.family if vehicle else None
    family_sql = "rv.model = :fam_model AND rv.model_year >= :fam_year"
    model_sql = "rv.model = :model"
    if family:
        model_sql = f"(rv.model = :model OR ({family_sql} AND r.summary ~* :fam_names))"

    r_where = ["rv.make = :make", model_sql]
    r_params: dict[str, Any] = {"make": canon_make, "model": canon_model}
    if model_year is not None:
        r_where.append("rv.model_year = :model_year")
        r_params["model_year"] = int(model_year)
    if comp_filter is not None:
        r_where.append("r.component ILIKE :comp_pat")
        r_params["comp_pat"] = f"%{comp_filter}%"
    if kw_filter is not None:
        r_where.append(
            "concat_ws(' ', r.component, r.summary, r.consequence, r.remedy) ILIKE :kw_pat"
        )
        r_params["kw_pat"] = f"%{kw_filter}%"
    if family:
        r_params.update(
            fam_model=family.model, fam_year=family.first_year, fam_names=family.names_variant
        )
    r_where_sql = " AND ".join(r_where)

    recall_rows = session.execute(
        text(
            f"""
            SELECT rv.model_year, COUNT(DISTINCT rv.campaign_number) AS recall_count
            FROM recall_vehicles rv
            JOIN recalls r ON r.campaign_number = rv.campaign_number
            WHERE {r_where_sql}
            GROUP BY rv.model_year
            ORDER BY rv.model_year ASC
            """
        ),
        r_params,
    ).mappings().all()

    total_distinct_recalls = int(
        session.execute(
            text(
                f"""
                SELECT COUNT(DISTINCT rv.campaign_number)
                FROM recall_vehicles rv
                JOIN recalls r ON r.campaign_number = rv.campaign_number
                WHERE {r_where_sql}
                """
            ),
            r_params,
        ).scalar()
        or 0
    )

    possible_recalls = 0
    if family:
        possible_where = " AND ".join(
            [w if w != model_sql else f"{family_sql} AND r.summary !~* :fam_names" for w in r_where]
        )
        possible_params = {k: v for k, v in r_params.items() if k != "model"}
        possible_recalls = int(
            session.execute(
                text(
                    f"""
                    SELECT COUNT(DISTINCT rv.campaign_number)
                    FROM recall_vehicles rv
                    JOIN recalls r ON r.campaign_number = rv.campaign_number
                    WHERE {possible_where}
                    """
                ),
                possible_params,
            ).scalar()
            or 0
        )

    by_year: dict[int, dict[str, int]] = {}
    for row in complaint_rows:
        yr = int(row["model_year"])
        by_year[yr] = {
            "complaint_count": int(row["complaint_count"]),
            "crash_count": int(row["crash_count"]),
            "fire_count": int(row["fire_count"]),
            "recall_count": 0,
        }
    for row in recall_rows:
        yr = int(row["model_year"])
        by_year.setdefault(
            yr,
            {"complaint_count": 0, "crash_count": 0, "fire_count": 0, "recall_count": 0},
        )
        by_year[yr]["recall_count"] = int(row["recall_count"])

    rows = [
        YearCountRow(
            model_year=yr,
            complaint_count=vals["complaint_count"],
            crash_count=vals["crash_count"],
            fire_count=vals["fire_count"],
            recall_count=vals["recall_count"],
        )
        for yr, vals in sorted(by_year.items())
    ]

    last_synced_at = get_vehicle_last_synced_at(
        session, make=canon_make, model=canon_model, model_year=model_year
    )

    filters_desc = []
    if comp_filter:
        filters_desc.append(f"NHTSA component matching '{comp_filter}'")
    if kw_filter:
        filters_desc.append(f"complaint and recall text containing '{kw_filter}'")
    scope = (
        f"Loaded US NHTSA records for {model_year or 'all loaded years'} {canon_make} {canon_model}"
        + (f" ({'; '.join(filters_desc)})" if filters_desc else "")
        + "."
    )

    return CountResult(
        make=canon_make,
        model=canon_model,
        model_year=model_year,
        component_filter=comp_filter,
        keyword_filter=kw_filter,
        rows=rows,
        total_complaints=int(totals_row["total_complaints"] or 0),
        total_crashes=int(totals_row["total_crashes"] or 0),
        total_fires=int(totals_row["total_fires"] or 0),
        total_distinct_recalls=total_distinct_recalls,
        last_synced_at=last_synced_at,
        scope_note=scope,
        possible_recalls=possible_recalls,
    )
