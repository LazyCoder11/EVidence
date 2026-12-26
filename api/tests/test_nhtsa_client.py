from typing import Any

import httpx
import pytest

from ev_finder.nhtsa_client import NhtsaApiError, NhtsaClient


def test_fetch_complaints_200(complaints_sample: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/complaints/complaintsByVehicle"
        assert request.url.params["model"] == "IONIQ 5"
        return httpx.Response(200, json=complaints_sample)

    with NhtsaClient(transport=httpx.MockTransport(handler)) as client:
        res = client.fetch_complaints(make="HYUNDAI", model="IONIQ 5", model_year=2022)

    assert res.http_status == 200
    assert res.is_empty is False
    assert len(res.records) == 3


def test_fetch_empty_400_complaints_and_recalls(
    complaints_empty_400: dict[str, Any],
    recalls_empty_400: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "complaints" in request.url.path:
            return httpx.Response(400, json=complaints_empty_400)
        return httpx.Response(400, json=recalls_empty_400)

    with NhtsaClient(transport=httpx.MockTransport(handler)) as client:
        c_res = client.fetch_complaints(make="HYUNDAI", model="IONIQ 5", model_year=2020)
        r_res = client.fetch_recalls(make="HYUNDAI", model="IONIQ 5", model_year=2020)

    assert c_res.is_empty is True and c_res.http_status == 400 and c_res.records == []
    assert r_res.is_empty is True and r_res.http_status == 400 and r_res.records == []


def test_real_400_error_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"message": "Invalid parameter"})

    with NhtsaClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(NhtsaApiError) as exc_info:
            client.fetch_complaints(make="HYUNDAI", model="IONIQ 5", model_year=2022)
    assert exc_info.value.status_code == 400


def test_504_retries_then_succeeds(recalls_sample: dict[str, Any]) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(504, text="<html>504 Gateway Time-out</html>")
        return httpx.Response(200, json=recalls_sample)

    with NhtsaClient(
        transport=httpx.MockTransport(handler),
        max_retries=3,
        backoff_base_seconds=0.5,
        sleep_fn=sleeps.append,
    ) as client:
        res = client.fetch_recalls(make="HYUNDAI", model="IONIQ 5", model_year=2023)

    assert calls == 3
    assert sleeps == [0.5, 1.0]
    assert res.http_status == 200
    assert len(res.records) == 4


def test_504_exhaustion_raises() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(504, text="<html>504</html>")

    with NhtsaClient(
        transport=httpx.MockTransport(handler),
        max_retries=2,
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(NhtsaApiError) as exc_info:
            client.fetch_recalls(make="HYUNDAI", model="IONIQ 5", model_year=2023)

    assert calls == 3
    assert exc_info.value.status_code == 504


def test_timeout_retries_then_raises() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    with NhtsaClient(
        transport=httpx.MockTransport(handler),
        max_retries=1,
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(NhtsaApiError):
            client.fetch_complaints(make="HYUNDAI", model="IONIQ 5", model_year=2022)

    assert calls == 2
