from datetime import datetime, timezone

from ev_finder.citations import (
    NO_EVIDENCE_MESSAGE,
    check_safety_language,
    extract_cited_ids,
    format_no_recall_note,
    verify_citations,
)


def test_extract_cited_ids_handles_formats_and_dedupes() -> None:
    text = (
        "Power loss reported [11572251] and recall [24V868000]. "
        "Also see [ODI 11572251, Recall 22V324000] and [11608839]."
    )
    assert extract_cited_ids(text) == ["11572251", "24V868000", "22V324000", "11608839"]


def test_verify_citations_accepts_only_retrieved_ids() -> None:
    ok = verify_citations(
        "Owner reported power loss [11572251]. Official recall exists [24V868000].",
        retrieved_ids={"11572251", "24V868000"},
    )
    assert ok.valid is True
    assert ok.cited_ids == ["11572251", "24V868000"]
    assert ok.invalid_ids == []

    bad = verify_citations(
        "Owner reported power loss [11572251] and also [99999999].",
        retrieved_ids={"11572251"},
    )
    assert bad.valid is False
    assert bad.invalid_ids == ["99999999"]


def test_verify_citations_rejects_uncited_claims_but_allows_no_evidence() -> None:
    uncited = verify_citations(
        "Yes, several owners reported losing power on the highway.",
        retrieved_ids={"11572251"},
    )
    assert uncited.valid is False
    assert uncited.reason is not None

    refusal = verify_citations(NO_EVIDENCE_MESSAGE, retrieved_ids={"11572251"})
    assert refusal.valid is True


def test_check_safety_language_catches_verdicts_and_hv_diy() -> None:
    assert check_safety_language("Owner reports mention loss of power [11572251].") == []
    assert "safety_verdict" in check_safety_language("Overall, this car is safe to drive.")
    assert "safety_verdict" in check_safety_language("The 2022 Ioniq 5 is unsafe.")
    assert "diy_high_voltage" in check_safety_language(
        "You should disconnect the high-voltage battery service plug yourself."
    )
    assert "diy_high_voltage" in check_safety_language("Cut the orange cable to reset.")


def test_format_no_recall_note_includes_scope_and_sync_date() -> None:
    ts = datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc)
    note = format_no_recall_note(ts)
    assert "loaded NHTSA data" in note
    assert "2026-12-25" in note

    none_note = format_no_recall_note(None)
    assert "unavailable" in none_note
