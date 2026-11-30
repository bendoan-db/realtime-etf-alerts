import json

import pandas as pd
import pytest
import requests

from etf_etl.features import SCORING_COLUMNS
from etf_etl.serving_client import CircuitBreaker, EndpointClient, EndpointUnavailable, LocalModel, to_payload
from helpers import FIXTURES


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeSession:
    """Answers with one prediction per input row, or with whatever `failure` says."""

    def __init__(self):
        self.calls = []
        self.failure = None

    def post(self, url, data, headers, timeout):
        self.calls.append({"url": url, "body": json.loads(data), "headers": headers, "timeout": timeout})
        if isinstance(self.failure, Exception):
            raise self.failure
        if self.failure is not None:
            return self.failure
        split = self.calls[-1]["body"]["dataframe_split"]
        id_position = split["columns"].index("event_id")
        return FakeResponse(body={"predictions": [{"event_id": row[id_position], "alert": False} for row in split["data"]]})


def frame(rows: int) -> pd.DataFrame:
    data = {column: [1.5] * rows for column in SCORING_COLUMNS}
    data.update(event_id=[f"q-{i}" for i in range(rows)], etf_id="ETF001", venue="XNAS", n_obs=[500] * rows)
    return pd.DataFrame(data)[SCORING_COLUMNS]


def client(session, clock=None, max_rows=2000) -> EndpointClient:
    breaker = CircuitBreaker(failures=3, retry_after_seconds=30, clock=clock or FakeClock())
    return EndpointClient(
        "etf-rules", timeout_ms=500, max_rows_per_request=max_rows, breaker=breaker,
        host="https://example.cloud.databricks.com", auth=lambda: {"Authorization": "Bearer t"}, session=session,
    )


def test_request_matches_the_rules_contract_fixture():
    """The request the pipeline sends has the shape the rules model is tested against."""
    fixture = json.loads((FIXTURES / "rules_request.json").read_text())["dataframe_split"]
    assert fixture["columns"] == SCORING_COLUMNS
    sent = json.loads(to_payload(pd.DataFrame(fixture["data"], columns=fixture["columns"])))
    assert sent == {"dataframe_split": fixture}


def test_response_fixture_has_the_columns_the_pipeline_reads():
    predictions = json.loads((FIXTURES / "rules_response.json").read_text())["predictions"]
    assert {"event_id", "alert", "max_abs_z", "reason_codes", "rules_version"} <= set(predictions[0])


def test_model_contract_fixtures_match_what_the_pipeline_sends_and_reads():
    request = json.loads((FIXTURES / "model_request.json").read_text())["dataframe_split"]
    assert request["columns"] == SCORING_COLUMNS
    predictions = json.loads((FIXTURES / "model_response.json").read_text())["predictions"]
    reads = {"event_id", "is_anomaly", "anomaly_score", "shap_feature_names", "shap_values", "reason_codes",
             "model_version"}
    assert all(reads <= set(row) for row in predictions)


def test_score_posts_to_the_endpoint_and_returns_rows_in_order():
    session = FakeSession()
    result = client(session).score(frame(3), params={"explain": "flagged"})
    (call,) = session.calls
    assert call["url"] == "https://example.cloud.databricks.com/serving-endpoints/etf-rules/invocations"
    assert call["headers"]["Authorization"] == "Bearer t" and call["timeout"] == 0.5
    assert call["body"]["params"] == {"explain": "flagged"}
    assert call["body"]["dataframe_split"]["columns"] == SCORING_COLUMNS
    assert list(result["event_id"]) == ["q-0", "q-1", "q-2"]


def test_large_frames_are_sent_in_chunks():
    session = FakeSession()
    result = client(session, max_rows=2).score(frame(5))
    assert [len(c["body"]["dataframe_split"]["data"]) for c in session.calls] == [2, 2, 1]
    assert list(result["event_id"]) == [f"q-{i}" for i in range(5)]


@pytest.mark.parametrize("failure", [
    FakeResponse(status_code=404, body={"error_code": "RESOURCE_DOES_NOT_EXIST"}),
    FakeResponse(status_code=200, body={"predictions": []}),
    requests.exceptions.Timeout("read timed out"),
])
def test_failures_are_reported_as_unavailable(failure):
    session = FakeSession()
    session.failure = failure
    with pytest.raises(EndpointUnavailable):
        client(session).score(frame(2))


def test_nan_in_the_frame_is_a_failure_not_a_silent_null():
    data = frame(2)
    data.loc[0, "bid_z"] = float("nan")
    with pytest.raises(EndpointUnavailable):
        client(FakeSession()).score(data)


def test_circuit_breaker_stops_calls_then_retries():
    session, clock = FakeSession(), FakeClock()
    endpoint = client(session, clock)
    session.failure = FakeResponse(status_code=503)
    for _ in range(3):
        with pytest.raises(EndpointUnavailable):
            endpoint.score(frame(1))
    assert len(session.calls) == 3 and endpoint.breaker.is_open

    for _ in range(5):                                   # open: no network calls at all
        with pytest.raises(EndpointUnavailable, match="circuit open"):
            endpoint.score(frame(1))
    assert len(session.calls) == 3

    clock.now += 31                                      # one trial call after the wait
    with pytest.raises(EndpointUnavailable):
        endpoint.score(frame(1))
    assert len(session.calls) == 4 and endpoint.breaker.is_open

    clock.now += 31
    session.failure = None                               # the endpoint is back
    endpoint.score(frame(1))
    assert not endpoint.breaker.is_open
    endpoint.score(frame(1))
    assert len(session.calls) == 6


def test_a_success_resets_the_failure_count():
    session = FakeSession()
    endpoint = client(session)
    for _ in range(2):
        session.failure = FakeResponse(status_code=503)
        with pytest.raises(EndpointUnavailable):
            endpoint.score(frame(1))
        session.failure = None
        endpoint.score(frame(1))
    assert not endpoint.breaker.is_open


class StubModel:
    def predict(self, data):
        return pd.DataFrame({"event_id": data["event_id"], "alert": False, "rules_version": "unversioned"})


def test_local_model_stamps_the_registered_version(monkeypatch):
    local = LocalModel("cat.sch.etf_rules_model", "champion", "rules_version")

    def refresh():
        local._model, local._version = StubModel(), "4"
    monkeypatch.setattr(local, "_refresh", refresh)
    result = local.score(frame(2))
    assert set(result["rules_version"]) == {"cat.sch.etf_rules_model/4"}


def test_local_model_that_cannot_load_is_unavailable_and_retries_later(monkeypatch):
    local = LocalModel("cat.sch.etf_rules_model", "champion", "rules_version", retry_seconds=30)
    attempts = []

    def refresh():
        attempts.append(1)
        raise RuntimeError("model not found")
    monkeypatch.setattr(local, "_refresh", refresh)
    for _ in range(3):
        with pytest.raises(EndpointUnavailable, match="model not found"):
            local.score(frame(1))
    assert len(attempts) == 1                            # not retried on every batch


def test_a_failed_refresh_keeps_the_loaded_model(monkeypatch):
    local = LocalModel("cat.sch.etf_rules_model", "champion", "rules_version", refresh_seconds=0)
    local._model, local._version, local._checked_at = StubModel(), "4", 0.0

    def refresh():
        raise RuntimeError("registry unreachable")
    monkeypatch.setattr(local, "_refresh", refresh)
    assert set(local.score(frame(1))["rules_version"]) == {"cat.sch.etf_rules_model/4"}
    assert "registry unreachable" in local.last_error
