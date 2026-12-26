import uuid

from langchain_core.documents import Document

from ev_finder.models import Complaint, Recall, RecallVehicle

EV_NAMESPACE = uuid.UUID("6b1b5e9a-3f54-4f16-9b93-2d5d5179f34a")
DEFAULT_MAX_CHARS = 3000
DEFAULT_OVERLAP = 300


def chunk_uuid(logical_key: str) -> str:
    """Return a deterministic UUID string for idempotent vector upserts."""
    return str(uuid.uuid5(EV_NAMESPACE, logical_key))


def split_text(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Keep text as one chunk unless it exceeds max_chars."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            # Prefer paragraph, sentence, or whitespace boundary in the latter half.
            floor = start + max_chars // 2
            split_at = -1
            for sep in ("\n\n", ". ", " "):
                pos = cleaned.rfind(sep, floor, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(start + 1, end - overlap)

    return chunks


def complaint_to_documents(
    complaint: Complaint,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Document]:
    pieces = split_text(complaint.summary, max_chars=max_chars, overlap=overlap)
    if not pieces:
        pieces = [""]

    date_str = complaint.date_filed.isoformat() if complaint.date_filed else ""
    docs: list[Document] = []
    for idx, piece in enumerate(pieces):
        logical_key = (
            f"complaint:{complaint.make}:{complaint.model}:{complaint.model_year}:"
            f"{complaint.odi_number}:{idx}"
        )
        content = (
            f"Source: NHTSA Complaint (unverified owner report)\n"
            f"Record ID: {complaint.odi_number}\n"
            f"Vehicle: {complaint.model_year} {complaint.make} {complaint.model}\n"
            f"Components: {complaint.raw_components}\n"
            f"Date Filed: {date_str or 'unknown'}\n\n"
            f"{piece}"
        )
        docs.append(
            Document(
                id=chunk_uuid(logical_key),
                page_content=content,
                metadata={
                    "source_type": "complaint",
                    "record_id": str(complaint.odi_number),
                    "make": complaint.make,
                    "model": complaint.model,
                    "model_year": int(complaint.model_year),
                    "component": complaint.raw_components,
                    "record_date": date_str,
                    "crash": bool(complaint.crash),
                    "fire": bool(complaint.fire),
                    "injuries": int(complaint.injuries),
                    "deaths": int(complaint.deaths),
                    "chunk_index": idx,
                    "chunk_count": len(pieces),
                },
            )
        )
    return docs


def recall_to_documents(
    recall: Recall,
    link: RecallVehicle,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Document]:
    # Omit boilerplate Notes hotline text so keyword queries don't match every recall.
    body = (
        f"Component: {recall.component}\n"
        f"Summary: {recall.summary}\n"
        f"Consequence: {recall.consequence}\n"
        f"Remedy: {recall.remedy}"
    )
    pieces = split_text(body, max_chars=max_chars, overlap=overlap)
    date_str = (
        recall.report_received_date.isoformat() if recall.report_received_date else ""
    )

    docs: list[Document] = []
    for idx, piece in enumerate(pieces):
        logical_key = (
            f"recall:{link.make}:{link.model}:{link.model_year}:"
            f"{recall.campaign_number}:{idx}"
        )
        content = (
            f"Source: NHTSA Official Recall\n"
            f"Campaign Number: {recall.campaign_number}\n"
            f"Vehicle: {link.model_year} {link.make} {link.model}\n"
            f"Report Received Date: {date_str or 'unknown'}\n\n"
            f"{piece}"
        )
        docs.append(
            Document(
                id=chunk_uuid(logical_key),
                page_content=content,
                metadata={
                    "source_type": "recall",
                    "record_id": recall.campaign_number,
                    "make": link.make,
                    "model": link.model,
                    "model_year": int(link.model_year),
                    "component": recall.component,
                    "record_date": date_str,
                    "action_number": recall.action_number,
                    "park_it": bool(recall.park_it),
                    "park_outside": bool(recall.park_outside),
                    "ota_update": bool(recall.ota_update),
                    "chunk_index": idx,
                    "chunk_count": len(pieces),
                },
            )
        )
    return docs
