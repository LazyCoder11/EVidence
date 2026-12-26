import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class NhtsaApiError(RuntimeError):
    """Raised when an NHTSA API call fails permanently or returns unexpected data."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class FetchResult:
    records: list[dict[str, Any]]
    http_status: int
    is_empty: bool


def _is_empty_400_payload(payload: Any, count_key: str) -> bool:
    if not isinstance(payload, dict):
        return False
    results = payload.get("results")
    count = payload.get(count_key)
    return isinstance(results, list) and len(results) == 0 and count == 0


class NhtsaClient:
    def __init__(
        self,
        *,
        base_url: str = "https://api.nhtsa.gov",
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._sleep = sleep_fn
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"User-Agent": "EVidence/0.1"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "NhtsaClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def fetch_complaints(
        self, *, make: str, model: str, model_year: int
    ) -> FetchResult:
        return self._fetch(
            path="/complaints/complaintsByVehicle",
            params={"make": make, "model": model, "modelYear": model_year},
            count_key="count",
        )

    def fetch_recalls(self, *, make: str, model: str, model_year: int) -> FetchResult:
        return self._fetch(
            path="/recalls/recallsByVehicle",
            params={"make": make, "model": model, "modelYear": model_year},
            count_key="Count",
        )

    def fetch_model_names(self, *, make: str, model_year: int, source_type: str) -> list[str]:
        """Every name NHTSA files a brand's cars under, e.g. "MODEL 3 (ALL VARIANTS)"."""
        found = self._fetch(
            path="/products/vehicle/models",
            params={"modelYear": model_year, "make": make, "issueType": source_type[0]},
            count_key="count",
        )
        return list(dict.fromkeys(str(r.get("model", "")).strip() for r in found.records))

    def _fetch(
        self, *, path: str, params: dict[str, Any], count_key: str
    ) -> FetchResult:
        last_error: str = ""
        last_status: int | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.get(path, params=params)
                last_status = response.status_code
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"Transport error on {path}: {exc}"
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise NhtsaApiError(last_error, status_code=last_status) from exc

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = (
                    f"Retryable HTTP {response.status_code} on {path} for {params}"
                )
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise NhtsaApiError(last_error, status_code=response.status_code)

            try:
                payload = response.json()
            except ValueError as exc:
                raise NhtsaApiError(
                    f"Invalid JSON from {path} (HTTP {response.status_code})",
                    status_code=response.status_code,
                ) from exc

            if response.status_code == 400 and _is_empty_400_payload(
                payload, count_key
            ):
                return FetchResult(records=[], http_status=400, is_empty=True)

            if response.status_code != 200:
                raise NhtsaApiError(
                    f"Unexpected HTTP {response.status_code} on {path} for {params}",
                    status_code=response.status_code,
                )

            if not isinstance(payload, dict) or not isinstance(
                payload.get("results"), list
            ):
                raise NhtsaApiError(
                    f"Unexpected response shape on {path} for {params}",
                    status_code=response.status_code,
                )

            results: list[dict[str, Any]] = payload["results"]
            return FetchResult(
                records=results,
                http_status=response.status_code,
                is_empty=len(results) == 0,
            )

        raise NhtsaApiError(last_error, status_code=last_status)
