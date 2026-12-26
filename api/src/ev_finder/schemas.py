from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ev_finder.privacy import redact_all

MIN_PLAUSIBLE_INCIDENT_DATE = date(2010, 1, 1)


def strip_vin(value: Any) -> Any:
    """Recursively return a copy of JSON-like data with any 'vin' keys removed."""
    if isinstance(value, dict):
        return {k: strip_vin(v) for k, v in value.items() if k.lower() != "vin"}
    if isinstance(value, list):
        return [strip_vin(item) for item in value]
    return value


def assert_no_vin(value: Any) -> None:
    """Raise ValueError if any nested dict still contains a 'vin' key."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k.lower() == "vin":
                raise ValueError(f"Forbidden key '{k}' found in sanitized payload")
            assert_no_vin(v)
    elif isinstance(value, list):
        for item in value:
            assert_no_vin(item)


def parse_mmddyyyy(raw: str | None) -> date | None:
    if not raw or not raw.strip():
        return None
    try:
        return datetime.strptime(raw.strip(), "%m/%d/%Y").date()
    except ValueError:
        return None


def parse_ddmmyyyy(raw: str | None) -> date | None:
    if not raw or not raw.strip():
        return None
    try:
        return datetime.strptime(raw.strip(), "%d/%m/%Y").date()
    except ValueError:
        return None


def split_components(raw: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip().upper()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


class NhtsaComplaintRaw(BaseModel):
    """Schema matching api.nhtsa.gov/complaints/complaintsByVehicle items."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    odiNumber: int
    manufacturer: str | None = None
    crash: bool = False
    fire: bool = False
    numberOfInjuries: int = 0
    numberOfDeaths: int = 0
    dateOfIncident: str | None = None
    dateComplaintFiled: str | None = None
    components: str = ""
    summary: str = ""
    products: list[dict[str, Any]] = Field(default_factory=list)


class NhtsaRecallRaw(BaseModel):
    """Schema matching api.nhtsa.gov/recalls/recallsByVehicle items."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    NHTSACampaignNumber: str
    NHTSAActionNumber: str | None = None
    Manufacturer: str | None = None
    Make: str
    Model: str
    ModelYear: int
    Component: str
    ReportReceivedDate: str | None = None
    Summary: str = ""
    Consequence: str = ""
    Remedy: str = ""
    Notes: str | None = None
    parkIt: bool = False
    parkOutSide: bool = False
    overTheAirUpdate: bool = False


class NormalizedComplaint(BaseModel):
    source_type: str = "complaint"
    odi_number: int
    make: str
    model: str
    model_year: int
    manufacturer: str | None
    raw_components: str
    components: list[str]
    date_of_incident: date | None
    date_filed: date | None
    date_incident_raw: str | None
    crash: bool
    fire: bool
    injuries: int
    deaths: int
    summary: str
    raw_json: dict[str, Any]


class NormalizedRecall(BaseModel):
    source_type: str = "recall"
    campaign_number: str
    action_number: str | None
    make: str
    model: str
    model_year: int
    manufacturer: str | None
    component: str
    report_received_date: date | None
    summary: str
    consequence: str
    remedy: str
    notes: str | None
    park_it: bool
    park_outside: bool
    ota_update: bool
    raw_json: dict[str, Any]


def normalize_complaint(
    payload: dict[str, Any], *, make: str, model: str, model_year: int
) -> NormalizedComplaint:
    sanitized = redact_all(strip_vin(payload))
    assert_no_vin(sanitized)
    parsed = NhtsaComplaintRaw.model_validate(sanitized)

    date_filed = parse_mmddyyyy(parsed.dateComplaintFiled)
    incident_parsed = parse_mmddyyyy(parsed.dateOfIncident)
    date_incident_raw: str | None = None

    if parsed.dateOfIncident and parsed.dateOfIncident.strip():
        is_sentinel = (
            incident_parsed is None
            or incident_parsed < MIN_PLAUSIBLE_INCIDENT_DATE
            or (date_filed is not None and incident_parsed > date_filed)
        )
        if is_sentinel:
            date_incident_raw = parsed.dateOfIncident.strip()
            incident_parsed = None

    raw_components = parsed.components.strip()
    return NormalizedComplaint(
        odi_number=parsed.odiNumber,
        make=make.strip().upper(),
        model=model.strip().upper(),
        model_year=model_year,
        manufacturer=parsed.manufacturer.strip() if parsed.manufacturer else None,
        raw_components=raw_components,
        components=split_components(raw_components),
        date_of_incident=incident_parsed,
        date_filed=date_filed,
        date_incident_raw=date_incident_raw,
        crash=parsed.crash,
        fire=parsed.fire,
        injuries=parsed.numberOfInjuries,
        deaths=parsed.numberOfDeaths,
        summary=parsed.summary,
        raw_json=sanitized,
    )


def normalize_recall(
    payload: dict[str, Any], *, make: str, model: str, model_year: int
) -> NormalizedRecall:
    parsed = NhtsaRecallRaw.model_validate(payload)
    sanitized = strip_vin(payload)
    assert_no_vin(sanitized)

    return NormalizedRecall(
        campaign_number=parsed.NHTSACampaignNumber.strip().upper(),
        action_number=(
            parsed.NHTSAActionNumber.strip() if parsed.NHTSAActionNumber else None
        ),
        make=make.strip().upper(),
        model=model.strip().upper(),
        model_year=model_year,
        manufacturer=parsed.Manufacturer.strip() if parsed.Manufacturer else None,
        component=parsed.Component.strip(),
        report_received_date=parse_ddmmyyyy(parsed.ReportReceivedDate),
        summary=parsed.Summary,
        consequence=parsed.Consequence,
        remedy=parsed.Remedy,
        notes=parsed.Notes,
        park_it=parsed.parkIt,
        park_outside=parsed.parkOutSide,
        ota_update=parsed.overTheAirUpdate,
        raw_json=sanitized,
    )
