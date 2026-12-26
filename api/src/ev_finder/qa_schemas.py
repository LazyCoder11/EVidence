from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExtractedQuery(BaseModel):
    """Structured query extracted from a natural-language user question."""

    model_config = ConfigDict(extra="forbid")

    make: str | None = Field(
        default=None, description="Vehicle make in uppercase, e.g. HYUNDAI, TESLA, CHEVROLET"
    )
    model: str | None = Field(
        default=None, description="Exact NHTSA model name, e.g. 'IONIQ 5', 'IONIQ 5 N', 'MODEL 3'"
    )
    model_year: int | None = Field(
        default=None, description="4-digit model year if specified, e.g. 2022"
    )
    component: str | None = Field(
        default=None,
        description=(
            "NHTSA component filter ONLY if clearly requested as a component category "
            "(e.g. 'ELECTRICAL SYSTEM', 'SERVICE BRAKES', 'STEERING'). Otherwise null."
        ),
    )
    keyword: str | None = Field(
        default=None,
        description="Optional keyword for count queries over complaint text (e.g. 'ICCU', 'battery').",
    )
    intent: Literal["search", "count"] = Field(
        default="search",
        description="'count' for how-many/by-year questions; 'search' for defect/recall lookups.",
    )

    @field_validator("make", "model")
    @classmethod
    def _normalize_vehicle(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None

    @field_validator("component", "keyword")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @property
    def has_vehicle(self) -> bool:
        return bool(self.make and self.model)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    make: str | None = None
    model: str | None = None
    model_year: int | None = None


class SourceRecord(BaseModel):
    source_type: Literal["complaint", "recall"]
    record_id: str
    make: str
    model: str
    model_year: int
    model_years: list[int] = Field(default_factory=list)
    component: str
    record_date: str | None = None
    excerpt: str
    flags: dict[str, Any] = Field(default_factory=dict)
    match_note: str | None = None


class YearCountDTO(BaseModel):
    model_year: int
    complaint_count: int
    crash_count: int
    fire_count: int
    recall_count: int


class CountResponse(BaseModel):
    make: str
    model: str
    model_year: int | None = None
    component_filter: str | None = None
    keyword_filter: str | None = None
    rows: list[YearCountDTO]
    total_complaints: int
    total_crashes: int
    total_fires: int
    total_distinct_recalls: int
    possible_recalls: int = 0
    disclaimer: str
    scope_note: str


class AskResponse(BaseModel):
    status: Literal["answered", "needs_vehicle", "no_evidence", "rejected"]
    intent: Literal["search", "count"] | None = None
    answer: str
    extracted_query: ExtractedQuery
    recalls: list[SourceRecord] = Field(default_factory=list)
    complaints: list[SourceRecord] = Field(default_factory=list)
    recall_notice: str | None = None
    counts: CountResponse | None = None
    cited_ids: list[str] = Field(default_factory=list)
    invalid_cited_ids: list[str] = Field(default_factory=list)
    last_synced_at: datetime | None = None
    warnings: list[str] = Field(default_factory=list)
