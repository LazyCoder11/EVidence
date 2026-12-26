from types import SimpleNamespace
from typing import Any

import pytest

from ev_finder.config import Settings
from ev_finder.qa_schemas import ExtractedQuery
from ev_finder.qa_service import (
    LangChainAnswerGenerator,
    LangChainQueryExtractor,
    LLMUnavailableError,
    build_chat_models,
)


class ApiError(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeModel:
    def __init__(self, result: Any) -> None:
        self.result, self.calls = result, 0

    def with_structured_output(self, _schema: Any) -> "FakeModel":
        return self

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _text(value: str) -> SimpleNamespace:
    return SimpleNamespace(content=value)


def test_backup_is_not_used_while_the_main_model_works() -> None:
    main, backup = FakeModel(_text("main")), FakeModel(_text("backup"))
    assert LangChainAnswerGenerator(main, backup).generate("s", "u") == "main"
    assert backup.calls == 0


@pytest.mark.parametrize("status", [429, 503])
def test_backup_takes_over_when_the_main_model_fails(status: int) -> None:
    broken = FakeModel(ApiError(status))
    assert LangChainAnswerGenerator(broken, FakeModel(_text("backup"))).generate("s", "u") == "backup"
    query = ExtractedQuery(make="TESLA", model="MODEL 3")
    assert LangChainQueryExtractor(broken, FakeModel(query)).extract("q") == query


def test_unusable_question_reading_also_moves_to_the_backup() -> None:
    query = ExtractedQuery(make="TESLA", model="MODEL 3")
    assert LangChainQueryExtractor(FakeModel(None), FakeModel(query)).extract("q") == query


def test_clear_error_when_every_model_fails() -> None:
    with pytest.raises(LLMUnavailableError) as limited:
        LangChainAnswerGenerator(FakeModel(ApiError(503)), FakeModel(ApiError(429))).generate("s", "u")
    assert limited.value.rate_limited
    with pytest.raises(LLMUnavailableError) as down:
        LangChainAnswerGenerator(FakeModel(ApiError(503))).generate("s", "u")
    assert not down.value.rate_limited


def test_models_are_built_in_order_without_repeats() -> None:
    settings = Settings(groq_api_key="test", chat_model_name="a", chat_fallback_model_names=" b, a ,,c")
    assert [m.model_name for m in build_chat_models(settings)] == ["a", "b", "c"]
