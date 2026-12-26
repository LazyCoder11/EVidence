"""The cars EVidence covers, and how to recognise their names.

To add a car, add it here first, then load and index its records.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RecallFamily:
    """NHTSA files some variants' recalls under the main model."""

    model: str
    first_year: int
    # Must work in both Python `re` and PostgreSQL `~*`.
    names_variant: str


@dataclass(frozen=True)
class Vehicle:
    make: str
    model: str
    pattern: re.Pattern[str]
    first_year: int
    family: RecallFamily | None = None


# Order matters: longer names come before the names they contain.
VEHICLES: tuple[Vehicle, ...] = (
    Vehicle(
        "HYUNDAI",
        "IONIQ 5 N",
        re.compile(r"\bioniq[\s-]*5[\s-]*[\"'\u201c\u201d]*n\b[\"'\u201c\u201d]*", re.I),
        2025,
        RecallFamily("IONIQ 5", 2025, "ioniq\\s*5\\s*[\"'\u201c\u201d]*n([^a-z]|$)"),
    ),
    Vehicle("HYUNDAI", "IONIQ 5", re.compile(r"\bioniq[\s-]*5\b", re.I), 2022),
    Vehicle("TESLA", "MODEL 3", re.compile(r"\bmodel[\s-]*3\b", re.I), 2017),
    Vehicle("CHEVROLET", "BOLT EUV", re.compile(r"\bbolt[\s-]*euv\b", re.I), 2022),
    # A bare "bolt" is usually hardware, so it needs a capital, a brand or a year.
    Vehicle(
        "CHEVROLET",
        "BOLT EV",
        re.compile(r"(?i:\bbolt[\s-]*ev\b|\b(?:chevy|chevrolet|20\d\d)\s+bolt\b)|\bB(?:olt|OLT)\b"),
        2017,
    ),
)

_MAKE_ALIASES = {"CHEVY": "CHEVROLET", "GM": "CHEVROLET"}

_OTHER_CARS = re.compile(
    r"\b(?:kia|ev6|ev9|ford|mach-?e|lightning|rivian|nissan|leaf|ariya|volkswagen|vw|id\.?4|bmw"
    r"|audi|e-?tron|mercedes|porsche|taycan|polestar|volvo|lucid|toyota|subaru|honda|prologue"
    r"|genesis|gv60|cadillac|lyriq|blazer|equinox|cybertruck|ioniq\s*[69]|model\s*[sxy])\b",
    re.I,
)


def find_vehicles(text: str) -> list[Vehicle]:
    """Covered cars named in free text."""
    remaining = text
    found: list[Vehicle] = []
    for vehicle in VEHICLES:
        if vehicle.pattern.search(remaining):
            found.append(vehicle)
            remaining = vehicle.pattern.sub(" ", remaining)
    return found


def find_model_year(text: str) -> int | None:
    """The year written right beside a covered car, if there is exactly one."""
    years: set[int] = set()
    for vehicle in VEHICLES:
        for car in vehicle.pattern.finditer(text):
            # The match itself may include the year, as in "2020 Bolt".
            before = re.search(
                r"\b(20[12]\d)\b(?:\s+(?:hyundai|tesla|chevrolet|chevy))?\s*$",
                text[: car.start()], re.I,
            )
            inside = re.match(r"(20[12]\d)\b", car.group())
            after = re.match(r"\s*\(?(20[12]\d)\b", text[car.end():])
            years.update(int(m.group(1)) for m in (before, inside, after) if m)
    return years.pop() if len(years) == 1 else None


def mentions_other_car(text: str) -> bool:
    return bool(_OTHER_CARS.search(text))


def resolve_vehicle(make: str | None, model: str | None) -> Vehicle | None:
    """Match any spelling of a make and model to a covered car."""
    if not model or not model.strip():
        return None
    name = "Bolt" if model.strip().upper() == "BOLT" else model
    found = find_vehicles(name)
    if not found:
        return None
    canon_make = (make or "").strip().upper()
    canon_make = _MAKE_ALIASES.get(canon_make, canon_make)
    if canon_make and canon_make != found[0].make:
        return None
    return found[0]


def names_only_variant(family: RecallFamily, summary: str) -> bool:
    """True when a recall names the variant and never the plain model."""
    without_variant, hits = re.subn(family.names_variant, " ", summary, flags=re.I)
    return hits > 0 and not re.search(re.escape(family.model), without_variant, re.I)
