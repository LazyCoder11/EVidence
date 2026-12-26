from datetime import datetime, timezone

import pytest

from ev_finder.citations import (
    NO_EVIDENCE_MESSAGE,
    check_safety_language,
    extract_cited_ids,
    format_no_recall_note,
    normalize_answer,
    review_answer,
)

IDS = {"11572251", "24V868000"}
NB = "\u2011"  # the special hyphen the AI model often writes


def test_extract_cited_ids_handles_formats_and_dedupes() -> None:
    text = (
        "Power loss reported [11572251] and recall [24V868000]. "
        "Also see [ODI 11572251, Recall 22V324000] and [11608839]."
    )
    assert extract_cited_ids(text) == ["11572251", "24V868000", "22V324000", "11608839"]


def test_normalize_answer_repairs_lookalike_characters() -> None:
    assert normalize_answer(f"high{NB}voltage\u202fbattery \u301024V868000\u3011") == (
        "high-voltage battery [24V868000]"
    )
    assert normalize_answer("[No matching records found.]") == "No matching records found."


def test_cited_answer_is_kept_whole() -> None:
    text = "**Recalls**\n- The ICCU may fail. [24V868000]\n- An owner lost power. [11572251]"
    res = review_answer(text, retrieved_ids=IDS, has_recalls=True)
    assert res.valid and res.text == text and res.removed == []
    assert res.cited_ids == ["24V868000", "11572251"]


def test_unretrieved_id_is_rejected_inside_or_outside_brackets() -> None:
    for text in ("Lost power [11572251] and [99999999].", "Recall 23V123000 applies. [11572251]"):
        res = review_answer(text, retrieved_ids=IDS, has_recalls=True)
        assert res.valid is False
        assert res.invalid_ids


def test_phone_numbers_and_years_are_not_treated_as_record_ids() -> None:
    res = review_answer(
        "- For 2022-2024 cars call Hyundai at 1-855-371-9460. [24V868000]",
        retrieved_ids=IDS, has_recalls=True,
    )
    assert res.valid


def test_uncited_claims_are_removed_even_next_to_a_cited_one() -> None:
    res = review_answer(
        "- The ICCU may fail. [24V868000]\n- The motor also explodes for no reason.",
        retrieved_ids=IDS, has_recalls=True,
    )
    assert res.valid
    assert "explodes" not in res.text
    assert res.removed == ["The motor also explodes for no reason."]


def test_uncited_sentence_after_the_citation_is_removed() -> None:
    res = review_answer(
        "- The ICCU may fail. [24V868000] The whole car will need replacing.",
        retrieved_ids=IDS, has_recalls=True,
    )
    assert res.text == "- The ICCU may fail. [24V868000]"
    assert res.removed


def test_heading_left_empty_by_a_removal_is_removed_too() -> None:
    res = review_answer(
        "**Recalls**\n- The ICCU may fail. [24V868000]\n**Other**\n- Uncited claim here today.",
        retrieved_ids=IDS, has_recalls=True,
    )
    assert "Other" not in res.text


def test_answer_with_only_uncited_claims_is_rejected() -> None:
    res = review_answer("Yes, several owners lost power.", retrieved_ids=IDS, has_recalls=True)
    assert res.valid is False
    assert "source" in (res.reason or "")


def test_no_evidence_cannot_smuggle_in_claims() -> None:
    res = review_answer(
        "No matching records found. But the car is great and everyone loves it.",
        retrieved_ids=IDS, has_recalls=True,
    )
    assert res.valid
    assert res.text == NO_EVIDENCE_MESSAGE


def test_no_recall_statement_is_accepted_only_when_true() -> None:
    line = "No recall found in the loaded NHTSA data."
    ok = review_answer(line, retrieved_ids={"11572251"}, has_recalls=False)
    assert ok.valid and ok.text == line
    wrong = review_answer(line, retrieved_ids=IDS, has_recalls=True)
    assert wrong.valid is False


@pytest.mark.parametrize(
    "text",
    [
        "Dealers will replace the high voltage battery system assembly, free of charge. [26V432000]",
        "Dealers will replace the high-voltage battery. [26V432000]",
        f"Dealers will replace the high{NB}voltage battery. [26V432000]",
        "Tesla Service will replace the pyrotechnic battery disconnect. [23V434000]",
        "A defective battery disconnect may not isolate the vehicle's high voltage battery. [23V434000]",
        "The dealer replaced the high-voltage battery twice. [11572251]",
        "Do not open the high-voltage battery. [26V432000]",
        "I cannot provide DIY high-voltage repair advice.",
        "I cannot determine whether a vehicle is safe or unsafe.",
        "I cannot determine whether your 2022 Ioniq 5 is safe to drive.",
        "The owner said the car was not safe to drive. [11572251]",
        "An owner reported that the vehicle is unsafe. [11572251]",
        "Pull over in a safe place. [11572251]",
    ],
)
def test_safety_check_allows_official_and_reported_text(text: str) -> None:
    assert check_safety_language(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "You should disconnect the high-voltage battery service plug yourself.",
        "Cut the orange cable to reset.",
        f"Unplug the high{NB}voltage connector first. [26V432000]",
        "Dealers will replace it, but you can unplug the high-voltage connector.",
        "Dealers can help, then remove the high voltage battery cover.",
        "Try unplugging the high-voltage connector.",
        "Do not forget to disconnect the high voltage battery.",
        "The high-voltage battery should be disconnected first.",
        "Open the battery pack and check the fuse.",
    ],
)
def test_safety_check_blocks_high_voltage_instructions(text: str) -> None:
    assert "diy_high_voltage" in check_safety_language(text)


@pytest.mark.parametrize(
    "text",
    [
        "Overall, this car is safe to drive.",
        "The 2022 Ioniq 5 is unsafe.",
        "Your Ioniq 5 is safe.",
        "It is perfectly safe to keep driving it.",
        "It's safe to continue driving.",
        "These vehicles are unsafe.",
        "You're fine to drive it home.",
        "Owners report the car is safe to drive. [11572251]",
        "I cannot determine whether it is safe, but it is perfectly safe to drive.",
    ],
)
def test_safety_check_blocks_verdicts(text: str) -> None:
    assert "safety_verdict" in check_safety_language(text)


def test_format_no_recall_note_includes_scope_and_sync_date() -> None:
    note = format_no_recall_note(datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc))
    assert "loaded NHTSA data" in note
    assert "2026-12-25" in note
    assert "unavailable" in format_no_recall_note(None)
