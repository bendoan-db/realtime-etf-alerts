"""Clients for the alerting endpoints.

`EndpointClient` posts a scoring frame to a Model Serving endpoint. A circuit
breaker stops calling an endpoint that keeps failing, so an unavailable (or not
yet deployed) endpoint does not add a timeout to every micro-batch.
`LocalModel` scores with a registered model loaded in-process; the pipeline uses
it for the rules when their endpoint is unavailable.
"""

from __future__ import annotations

import json
import time

import pandas as pd
import requests


class EndpointUnavailable(Exception):
    """The endpoint could not be used for this batch."""


class CircuitBreaker:
    def __init__(self, failures: int, retry_after_seconds: float, clock=time.monotonic):
        self.failure_threshold = failures
        self.retry_after_seconds = retry_after_seconds
        self._clock = clock
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        return self._opened_at is not None

    def allow(self) -> bool:
        """False while the breaker is open; one trial call is allowed after the wait."""
        if self._opened_at is None:
            return True
        return self._clock() - self._opened_at >= self.retry_after_seconds

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_at = self._clock()


def to_payload(frame: pd.DataFrame, params: dict | None = None) -> str:
    """Serialize a frame as an MLflow `dataframe_split` request."""
    body = {"dataframe_split": {"columns": list(frame.columns), "data": frame.to_numpy(dtype=object).tolist()}}
    if params:
        body["params"] = params
    return json.dumps(body, allow_nan=False)


class EndpointClient:
    def __init__(
        self,
        endpoint_name: str,
        timeout_ms: int,
        max_rows_per_request: int,
        breaker: CircuitBreaker,
        host: str | None = None,
        auth=None,
        session: requests.Session | None = None,
    ):
        self.endpoint_name = endpoint_name
        self.timeout_s = timeout_ms / 1000.0
        self.max_rows = max_rows_per_request
        self.breaker = breaker
        self._host = host
        self._auth = auth            # callable returning request headers
        self._session = session or requests.Session()

    def _resolve_workspace(self) -> None:
        if self._host is None or self._auth is None:
            from databricks.sdk import WorkspaceClient

            config = WorkspaceClient().config
            self._host = config.host.rstrip("/")
            self._auth = config.authenticate

    def score(self, frame: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        """Score a frame; returns one output row per input row, in order.

        Raises EndpointUnavailable if the breaker is open or the call fails.
        """
        if not self.breaker.allow():
            raise EndpointUnavailable(f"{self.endpoint_name}: circuit open")
        try:
            self._resolve_workspace()
            url = f"{self._host}/serving-endpoints/{self.endpoint_name}/invocations"
            predictions: list[dict] = []
            for start in range(0, len(frame), self.max_rows):
                chunk = frame.iloc[start:start + self.max_rows]
                response = self._session.post(
                    url,
                    data=to_payload(chunk, params),
                    headers={**self._auth(), "Content-Type": "application/json"},
                    timeout=self.timeout_s,
                )
                if response.status_code != 200:
                    raise EndpointUnavailable(
                        f"{self.endpoint_name}: HTTP {response.status_code} {response.text[:200]}"
                    )
                rows = response.json()["predictions"]
                if len(rows) != len(chunk):
                    raise EndpointUnavailable(
                        f"{self.endpoint_name}: {len(rows)} predictions for {len(chunk)} rows"
                    )
                predictions.extend(rows)
        except EndpointUnavailable:
            self.breaker.record_failure()
            raise
        except Exception as error:      # timeouts, connection errors, malformed responses
            self.breaker.record_failure()
            raise EndpointUnavailable(f"{self.endpoint_name}: {type(error).__name__}: {error}") from error
        self.breaker.record_success()
        return pd.DataFrame(predictions)


class LocalModel:
    """A registered model loaded in-process, tracked by alias."""

    def __init__(
        self,
        model_full_name: str,
        alias: str,
        version_column: str,
        refresh_seconds: float = 300.0,
        retry_seconds: float = 30.0,
    ):
        self.model_full_name = model_full_name
        self.alias = alias
        self.version_column = version_column
        self.refresh_seconds = refresh_seconds      # how often to look for a moved alias
        self.retry_seconds = retry_seconds          # how often to retry while nothing is loaded
        self.last_error: str | None = None
        self._model = None
        self._version: str | None = None
        self._checked_at: float | None = None

    def _refresh(self) -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_registry_uri("databricks-uc")
        version = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(
            self.model_full_name, self.alias
        ).version
        if self._model is None or str(version) != self._version:
            self._model = mlflow.pyfunc.load_model(f"models:/{self.model_full_name}/{version}")
            self._version = str(version)

    def ensure_loaded(self) -> bool:
        """Load the model if needed and follow the alias. Returns whether a model is loaded.

        A failed refresh keeps whatever is already loaded.
        """
        interval = self.refresh_seconds if self._model is not None else self.retry_seconds
        if self._checked_at is not None and time.monotonic() - self._checked_at <= interval:
            return self._model is not None
        self._checked_at = time.monotonic()
        try:
            self._refresh()
            self.last_error = None
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
        return self._model is not None

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.ensure_loaded():
            raise EndpointUnavailable(f"{self.model_full_name}@{self.alias} not loaded: {self.last_error}")
        result = self._model.predict(frame)
        result[self.version_column] = f"{self.model_full_name}/{self._version}"
        return result.reset_index(drop=True)
