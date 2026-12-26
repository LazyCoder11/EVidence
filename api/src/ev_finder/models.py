from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ev_finder.db import Base


class Complaint(Base):
    __tablename__ = "complaints"
    __table_args__ = (
        CheckConstraint("source_type = 'complaint'", name="ck_complaints_source_type"),
        UniqueConstraint(
            "odi_number",
            "make",
            "model",
            "model_year",
            name="uq_complaints_odi_vehicle",
        ),
        Index("idx_complaints_vehicle", "make", "model", "model_year"),
        Index("idx_complaints_components", "components", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_type: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="complaint"
    )
    odi_number: Mapped[int] = mapped_column(BigInteger, nullable=False)
    make: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_year: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    manufacturer: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_components: Mapped[str] = mapped_column(Text, nullable=False)
    components: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    date_of_incident: Mapped[date | None] = mapped_column(Date, nullable=True)
    date_filed: Mapped[date | None] = mapped_column(Date, nullable=True)
    date_incident_raw: Mapped[str | None] = mapped_column(Text, nullable=True)
    crash: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    fire: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    injuries: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    deaths: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    raw_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Recall(Base):
    __tablename__ = "recalls"
    __table_args__ = (
        CheckConstraint("source_type = 'recall'", name="ck_recalls_source_type"),
    )

    campaign_number: Mapped[str] = mapped_column(Text, primary_key=True)
    source_type: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="recall"
    )
    action_number: Mapped[str | None] = mapped_column(Text, nullable=True)
    manufacturer: Mapped[str | None] = mapped_column(Text, nullable=True)
    component: Mapped[str] = mapped_column(Text, nullable=False)
    report_received_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    consequence: Mapped[str] = mapped_column(Text, nullable=False)
    remedy: Mapped[str] = mapped_column(Text, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    park_it: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    park_outside: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    ota_update: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    raw_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RecallVehicle(Base):
    __tablename__ = "recall_vehicles"
    __table_args__ = (
        Index("idx_recall_vehicles_lookup", "make", "model", "model_year"),
    )

    campaign_number: Mapped[str] = mapped_column(
        Text,
        ForeignKey("recalls.campaign_number", ondelete="CASCADE"),
        primary_key=True,
    )
    make: Mapped[str] = mapped_column(Text, primary_key=True)
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    model_year: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SyncRun(Base):
    __tablename__ = "sync_runs"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('complaint', 'recall', 'bulletin', 'investigation')",
            name="ck_sync_runs_source_type",
        ),
        CheckConstraint(
            "status IN ('success', 'empty', 'error')", name="ck_sync_runs_status"
        ),
        Index(
            "idx_sync_runs_latest",
            "source_type",
            "make",
            "model",
            "model_year",
            "status",
            "finished_at",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    make: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_year: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    record_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    finished_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class Bulletin(Base):
    """A manufacturer's message to dealers. NHTSA's file has the summary, not the full text."""

    __tablename__ = "bulletins"

    nhtsa_id: Mapped[str] = mapped_column(Text, primary_key=True)
    document_id: Mapped[str] = mapped_column(Text)
    communication_type: Mapped[str] = mapped_column(Text)
    communication_date: Mapped[date | None] = mapped_column(Date)
    added_date: Mapped[date | None] = mapped_column(Date)
    campaign_id: Mapped[str | None] = mapped_column(Text)
    components: Mapped[list[str]] = mapped_column(ARRAY(Text))
    summary: Mapped[str] = mapped_column(Text)
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class BulletinVehicle(Base):
    __tablename__ = "bulletin_vehicles"
    __table_args__ = (Index("idx_bulletin_vehicles_lookup", "make", "model", "model_year"),)

    nhtsa_id: Mapped[str] = mapped_column(
        Text, ForeignKey("bulletins.nhtsa_id", ondelete="CASCADE"), primary_key=True
    )
    make: Mapped[str] = mapped_column(Text, primary_key=True)
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    model_year: Mapped[int] = mapped_column(SmallInteger, primary_key=True)


class Investigation(Base):
    __tablename__ = "investigations"

    action_number: Mapped[str] = mapped_column(Text, primary_key=True)
    manufacturer: Mapped[str] = mapped_column(Text)
    opened_date: Mapped[date | None] = mapped_column(Date)
    closed_date: Mapped[date | None] = mapped_column(Date)
    campaign_numbers: Mapped[list[str]] = mapped_column(ARRAY(Text))
    components: Mapped[list[str]] = mapped_column(ARRAY(Text))
    subject: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text)
    synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class InvestigationVehicle(Base):
    __tablename__ = "investigation_vehicles"
    __table_args__ = (
        Index("idx_investigation_vehicles_lookup", "make", "model", "model_year"),
    )

    action_number: Mapped[str] = mapped_column(
        Text, ForeignKey("investigations.action_number", ondelete="CASCADE"), primary_key=True
    )
    make: Mapped[str] = mapped_column(Text, primary_key=True)
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    model_year: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
