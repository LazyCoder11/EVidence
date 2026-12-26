from datetime import date

import pytest

from ev_finder.chunking import (
    chunk_uuid,
    complaint_to_documents,
    recall_to_documents,
    split_text,
)
from ev_finder.config import normalize_asyncpg_url
from ev_finder.models import Complaint, Recall, RecallVehicle


def test_normalize_asyncpg_url() -> None:
    raw = (
        "postgresql://user:pass@ep-demo-pooler.us-east-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require"
    )
    out = normalize_asyncpg_url(raw)
    assert out.startswith("postgresql+asyncpg://")
    assert "ssl=require" in out
    assert "sslmode" not in out
    assert "channel_binding" not in out


def test_split_text_single_and_long() -> None:
    short = "ICCU failed while driving on the highway."
    assert split_text(short, max_chars=100, overlap=20) == [short]

    long_text = " ".join(f"sentence{i}." for i in range(60))
    chunks = split_text(long_text, max_chars=150, overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 150 for c in chunks)
    # Overlap ensures boundary tokens appear in adjacent chunks
    assert chunks[0].split()[-1] in chunks[1]

    with pytest.raises(ValueError, match="overlap"):
        split_text("a" * 200, max_chars=100, overlap=100)


def test_chunk_uuid_is_deterministic() -> None:
    k = "complaint:HYUNDAI:IONIQ 5:2022:11783423:0"
    assert chunk_uuid(k) == chunk_uuid(k)
    assert chunk_uuid(k) != chunk_uuid(k.replace(":0", ":1"))


def test_complaint_to_documents_metadata_and_single_chunk() -> None:
    complaint = Complaint(
        odi_number=11783423,
        make="HYUNDAI",
        model="IONIQ 5",
        model_year=2022,
        manufacturer="Hyundai Motor America",
        raw_components="ELECTRICAL SYSTEM,POWER TRAIN",
        components=["ELECTRICAL SYSTEM", "POWER TRAIN"],
        date_of_incident=date(2026, 12, 8),
        date_filed=date(2026, 12, 8),
        crash=False,
        fire=False,
        injuries=0,
        deaths=0,
        summary="Lost propulsion power while accelerating onto freeway.",
        raw_json={},
    )
    docs = complaint_to_documents(complaint)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.id == chunk_uuid("complaint:HYUNDAI:IONIQ 5:2022:11783423:0")
    assert doc.metadata["source_type"] == "complaint"
    assert doc.metadata["record_id"] == "11783423"
    assert doc.metadata["make"] == "HYUNDAI"
    assert doc.metadata["model"] == "IONIQ 5"
    assert doc.metadata["model_year"] == 2022
    assert doc.metadata["record_date"] == "2026-12-08"
    assert "vin" not in {k.lower() for k in doc.metadata}
    assert "Lost propulsion power" in doc.page_content


def test_recall_to_documents_omits_boilerplate_notes() -> None:
    recall = Recall(
        campaign_number="24V868000",
        action_number="PE23011",
        manufacturer="Hyundai Motor America",
        component="ELECTRICAL SYSTEM:12V/24V/48V BATTERY",
        report_received_date=date(2024, 11, 18),
        summary="The ICCU may become damaged and stop charging the 12-volt battery.",
        consequence="Loss of drive power increases risk of a crash.",
        remedy="Dealers will inspect and replace the ICCU and update software.",
        notes="Call NHTSA Vehicle Safety Hotline at 1-888-327-4236.",
        park_it=False,
        park_outside=False,
        ota_update=False,
        raw_json={},
    )
    link = RecallVehicle(
        campaign_number="24V868000",
        make="HYUNDAI",
        model="IONIQ 5",
        model_year=2023,
    )
    docs = recall_to_documents(recall, link)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["source_type"] == "recall"
    assert doc.metadata["record_id"] == "24V868000"
    assert doc.metadata["model_year"] == 2023
    assert doc.metadata["record_date"] == "2024-11-18"
    assert "1-888-327-4236" not in doc.page_content
    assert "ICCU may become damaged" in doc.page_content
