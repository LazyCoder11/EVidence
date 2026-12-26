import json
from pathlib import Path
from typing import Any

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def complaints_sample() -> dict[str, Any]:
    return load_fixture("complaints_ioniq5_sample.json")


@pytest.fixture
def recalls_sample() -> dict[str, Any]:
    return load_fixture("recalls_ioniq5_sample.json")


@pytest.fixture
def complaints_empty_400() -> dict[str, Any]:
    return load_fixture("complaints_empty_400.json")


@pytest.fixture
def recalls_empty_400() -> dict[str, Any]:
    return load_fixture("recalls_empty_400.json")
