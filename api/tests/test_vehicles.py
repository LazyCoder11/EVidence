import pytest

from ev_finder.vehicles import find_model_year, find_vehicles, resolve_vehicle


@pytest.mark.parametrize(
    ("make", "model", "expected"),
    [
        ("CHEVROLET", "BOLT", ("CHEVROLET", "BOLT EV")),
        ("Chevy", "bolt euv", ("CHEVROLET", "BOLT EUV")),
        ("CHEVROLET", "BOLT-EUV", ("CHEVROLET", "BOLT EUV")),
        ("TESLA", "MODEL3", ("TESLA", "MODEL 3")),
        ("TESLA", "MODEL 3 (ALL VARIANTS)", ("TESLA", "MODEL 3")),
        ("TESLA", "MODEL 3 LONG RANGE", ("TESLA", "MODEL 3")),
        (None, "ioniq5", ("HYUNDAI", "IONIQ 5")),
        ("HYUNDAI", "IONIQ 5N", ("HYUNDAI", "IONIQ 5 N")),
        ("HYUNDAI", "IONIQ 5 \u201cN\u201d", ("HYUNDAI", "IONIQ 5 N")),
        ("RIVIAN", "R1S", None),
        ("HYUNDAI", "IONIQ 6", None),
        ("TESLA", "MODEL Y", None),
        ("NISSAN", "BOLT", None),
        ("HYUNDAI", None, None),
    ],
)
def test_resolve_vehicle(make: str | None, model: str | None, expected: object) -> None:
    found = resolve_vehicle(make, model)
    assert ((found.make, found.model) if found else None) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("My 2022 ioniq5 died", ["IONIQ 5"]),
        ("Are there any recalls on the 2025 Hyundai Ioniq 5 N?", ["IONIQ 5 N"]),
        ("Ioniq 5 not charging", ["IONIQ 5"]),
        ("Is the Bolt EUV affected like the Bolt?", ["BOLT EUV", "BOLT EV"]),
        ("a bolt fell off my car", []),
        ("loose bolts on my Model 3", ["MODEL 3"]),
        ("Compare Kia EV6 and Ioniq 6", []),
    ],
)
def test_find_vehicles(question: str, expected: list[str]) -> None:
    assert sorted(v.model for v in find_vehicles(question)) == sorted(expected)


@pytest.mark.parametrize(
    ("question", "year"),
    [
        ("Do 2025 Model 3 owners report steering problems?", 2025),
        ("Is my 2022 Chevrolet Bolt EUV safe?", 2022),
        ("Ioniq 5 N 2025 recalls", 2025),
        ("my Model 3 (2021) won't start", 2021),
        ("Did the Model 3 get worse after 2023?", None),
        ("Compare the 2022 Ioniq 5 and the 2023 Ioniq 5", None),
        ("Ioniq 5 recalls", None),
    ],
)
def test_model_year_next_to_the_car(question: str, year: int | None) -> None:
    assert find_model_year(question) == year
