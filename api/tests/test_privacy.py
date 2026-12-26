from typing import Any

import pytest

from ev_finder.privacy import fix_encoding, redact, redact_all
from ev_finder.schemas import normalize_complaint


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("VIN KM8KRDAF1NU012345 stalled", "VIN [VIN removed] stalled"),
        ("my vin: km8krdaf1nu012345.", "my vin: [VIN removed]."),
        ("Partial 5YJ3E1EA7SF only", "Partial [VIN removed] only"),
        ("VIN # 1M8GDM9A1KP", "VIN # [VIN removed]"),
        ("car 1M8GDM9AXKP042788 failed", "car [VIN removed] failed"),
        ("Mail me at jane.doe+ev@example.co.uk please", "Mail me at [email removed] please"),
        ("Call (555) 234-5678 now", "Call [phone removed] now"),
        ("Call 555.234.5678 or +1 555-234-5678", "Call [phone removed] or [phone removed]"),
        ("Cell 5552345678", "Cell [phone removed]"),
    ],
)
def test_personal_details_are_removed(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Recall 24V868000 and complaint 11572251 on 12/31/2024",
        "Codes P1A9096, U110A00 and part 91950-GI000 at 72,000 miles",
        "Range fell from 303 to 180 miles between 2022-05-01 and 2024-10-11",
        "TSB 23-01-060H, recall 24V-868, DTC P0AA600",
        "Software v11 (2023.44.30.8 a1b2c3d4e5f6) installed",
        "Those bulletins are: 21NA14720NA261",
        "NHTSA Recall 20V70100021V650000",
        "See https://example.com/garage-fire/5552345678 for the story",
        "The ELECTRICAL SYSTEM was uncharacteristically slow after 12345 miles",
    ],
)
def test_useful_numbers_are_kept(text: str) -> None:
    assert redact(text) == text


def test_redact_all_covers_nested_text() -> None:
    out = redact_all({"a": ["x@y.com", 5], "b": {"c": "call 555-234-5678"}})
    assert out == {"a": ["[email removed]", 5], "b": {"c": "call [phone removed]"}}


def test_complaints_are_clean_before_they_are_stored(complaints_sample: dict[str, Any]) -> None:
    raw = dict(complaints_sample["results"][0],
               summary="VIN KM8KRDAF1NU012345, call 555-234-5678 or a@b.com")
    row = normalize_complaint(raw, make="HYUNDAI", model="IONIQ 5", model_year=2022)
    assert row.summary == "VIN [VIN removed], call [phone removed] or [email removed]"
    assert "KM8KRDAF1NU012345" not in str(row.raw_json) and "a@b.com" not in str(row.raw_json)


def test_fix_encoding() -> None:
    assert fix_encoding("light \u00e2\u0080\u009cON\u00e2\u0080\u009d 68\u00c2\u00b0F") == "light \u201cON\u201d 68\u00b0F"
    assert fix_encoding("\x93No Remote\x94 \x95 a\xa0b") == "\u201cNo Remote\u201d \u2022 a b"
    assert fix_encoding("OnStar\u00ae \u2013 caf\u00e9") == "OnStar\u00ae \u2013 caf\u00e9"
