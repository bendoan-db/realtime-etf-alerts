"""Narrative dispatch against an in-memory stand-in for Lakebase and a fake narrative endpoint."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from etf_etl.narratives import COMPLETE, FAILED, NarrativeDispatcher, to_request, to_rows
from etf_etl.serving_client import CircuitBreaker, EndpointClient, EndpointUnavailable, to_payload
from helpers import FIXTURES, narrative_events
from test_serving_client import FakeClock, FakeResponse

NOW = datetime(2026, 11, 30, 21, 30, tzinfo=timezone.utc)


class FakeStore:
    """The Lakebase methods the dispatcher uses, with the same selection rules as the SQL."""

    def __init__(self, tables=True):
        self.tables, self.created = tables, False
        self.events: list[dict] = []
        self.narratives: dict[str, dict] = {}
        self.logs: list[dict] = []

    def add(self, event_id, priority=3, event_type="raised", age_s=5.0, alert_type="PRICE_BAND_BREACH") -> dict:
        alert_id, _, seq = event_id.partition(":")
        payload = {"alert_id": alert_id, "event_type": event_type, "alert_type": alert_type, "priority": priority}
        event = {
            "event_id": event_id, "alert_id": alert_id, "event_seq": int(seq or 1), "event_type": event_type,
            "etf_id": "ETF001", "venue": "XNAS", "alert_type": alert_type, "priority": priority,
            "committed_at": NOW - timedelta(seconds=age_s), "payload": payload,
        }
        self.events.append(event)
        return event

    def narrative_tables_exist(self):
        return self.tables

    def create_tables(self):
        self.tables = self.created = True

    def load_pending_narratives(self, event_types, priorities, max_age_minutes, limit):
        pending = [
            e for e in self.events
            if e["committed_at"] > NOW - timedelta(minutes=max_age_minutes)
            and e["event_type"] in event_types and e["priority"] in priorities
            and e["event_id"] not in self.narratives
        ]
        return sorted(pending, key=lambda e: (e["priority"], e["committed_at"]))[:limit]

    def write_narratives(self, rows):
        new = [row for row in rows if row["event_id"] not in self.narratives]
        self.narratives.update({row["event_id"]: row for row in new})
        return len(new)

    def log_narrative_drain(self, row):
        self.logs.append(dict(row))


class FakeEndpoint:
    """Contract-shaped narrative endpoint: an LLM narrative unless told otherwise per event."""

    def __init__(self):
        self.requests: list[pd.DataFrame] = []
        self.outcomes: dict[str, dict] = {}
        self.failure: Exception | None = None

    def score(self, frame, params=None):
        self.requests.append(frame)
        if self.failure:
            raise self.failure
        rows = []
        for event_id, payload in zip(frame["event_id"], frame["payload"]):
            assert isinstance(payload, str) and json.loads(payload)      # the payload travels as a JSON string
            row = {
                "event_id": event_id, "narrative": f"Narrative for {event_id}.", "narrative_source": "llm",
                "llm_endpoint": "databricks-claude-sonnet-5-5", "prompt_tokens": 500, "completion_tokens": 160,
                "generation_ms": 1500.0, "error": None, "narrative_version": "cat.sch.etf_narrative_model/1",
            }
            row.update(self.outcomes.get(event_id, {}))
            rows.append(row)
        return pd.DataFrame(rows)


def dispatcher(cfg, store=None, endpoint=None, **settings) -> NarrativeDispatcher:
    if settings:
        cfg = cfg.model_copy(update={"narratives": cfg.narratives.model_copy(update=settings)})
    return NarrativeDispatcher(cfg, lakebase=store or FakeStore(), client=endpoint or FakeEndpoint())


def test_pending_events_are_narrated_and_stored(cfg):
    store = FakeStore()
    store.add("a1:1", priority=1)
    store.add("a2:1", priority=3, alert_type="MODEL_ANOMALY")
    worker = dispatcher(cfg, store)
    log = worker.drain()

    assert log["n_pending"] == 2 and log["n_written"] == 2 and log["n_llm"] == 2 and log["n_failed"] == 0
    assert log["ms_endpoint"] >= 0 and log["ms_total"] >= log["ms_endpoint"] and "error" not in log
    row = store.narratives["a1:1"]
    assert row["status"] == COMPLETE and row["narrative"] == "Narrative for a1:1."
    assert row["narrative_source"] == "llm" and row["narrative_version"] == "cat.sch.etf_narrative_model/1"
    assert (row["alert_id"], row["event_seq"], row["etf_id"], row["venue"], row["priority"]) == ("a1", 1, "ETF001", "XNAS", 1)
    assert row["alert_committed_at"] == store.events[0]["committed_at"]
    assert row["prompt_tokens"] == 500 and row["completion_tokens"] == 160 and row["error"] is None
    assert store.logs == [log]


def test_nothing_pending_costs_one_query_and_no_log_row(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    assert dispatcher(cfg, store, endpoint).drain() is None
    assert endpoint.requests == [] and store.logs == []


def test_an_event_is_narrated_once(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    store.add("a1:1")
    worker = dispatcher(cfg, store, endpoint)
    assert worker.drain()["n_written"] == 1
    assert worker.drain() is None and len(endpoint.requests) == 1
    # A second writer for the same event stores nothing.
    assert store.write_narratives([dict(store.narratives["a1:1"], narrative="other")]) == 0
    assert store.narratives["a1:1"]["narrative"] == "Narrative for a1:1."


def test_selection_follows_event_types_priorities_and_age(cfg):
    store = FakeStore()
    store.add("raised:1", priority=1)
    store.add("escalated:2", priority=1, event_type="updated")
    store.add("minor:1", priority=3)
    store.add("old:1", priority=1, age_s=31 * 60)

    worker = dispatcher(cfg, store)                              # shipped defaults: every alert, every priority
    worker.drain()
    assert set(store.narratives) == {"raised:1", "escalated:2", "minor:1"}

    store.narratives.clear()
    dispatcher(cfg, store, events=["raised"], priorities=[1, 2]).drain()
    assert set(store.narratives) == {"raised:1"}


def test_the_most_severe_alerts_are_narrated_first(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    store.add("p3-old:1", priority=3, age_s=60)
    store.add("p1-new:1", priority=1, age_s=1)
    store.add("p1-old:1", priority=1, age_s=30)
    store.add("p2:1", priority=2, age_s=10)
    worker = dispatcher(cfg, store, endpoint, max_alerts_per_request=2)
    worker.drain()
    assert list(endpoint.requests[0]["event_id"]) == ["p1-old:1", "p1-new:1"]
    worker.drain()
    assert list(endpoint.requests[1]["event_id"]) == ["p2:1", "p3-old:1"]


def test_a_template_narrative_is_complete_and_keeps_its_reason(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    store.add("a1:1")
    endpoint.outcomes["a1:1"] = {
        "narrative": "Alert: PRICE_BAND_BREACH.", "narrative_source": "template",
        "prompt_tokens": None, "completion_tokens": None, "error": "llm_timeout",
    }
    log = dispatcher(cfg, store, endpoint).drain()
    row = store.narratives["a1:1"]
    assert row["status"] == COMPLETE and row["narrative_source"] == "template" and row["error"] == "llm_timeout"
    assert row["prompt_tokens"] is None
    assert log["n_template"] == 1 and log["n_llm"] == 0


def test_a_payload_the_endpoint_cannot_use_is_stored_as_failed_and_not_retried(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    store.add("a1:1")
    endpoint.outcomes["a1:1"] = {
        "narrative": None, "narrative_source": None, "llm_endpoint": None, "error": "invalid_payload: missing fields",
    }
    worker = dispatcher(cfg, store, endpoint)
    assert worker.drain()["n_failed"] == 1
    row = store.narratives["a1:1"]
    assert row["status"] == FAILED and row["narrative"] is None and row["error"].startswith("invalid_payload")
    assert worker.drain() is None                                # terminal: it is not sent again


def test_an_endpoint_failure_leaves_events_pending(cfg):
    store, endpoint = FakeStore(), FakeEndpoint()
    store.add("a1:1")
    endpoint.failure = EndpointUnavailable("etf-narratives: HTTP 404")
    worker = dispatcher(cfg, store, endpoint)
    log = worker.drain()
    assert log["error"] == "narrative endpoint: etf-narratives: HTTP 404" and log["n_written"] == 0
    assert store.narratives == {} and store.logs == [log]

    endpoint.failure = None                                      # the endpoint is deployed; the alert is still waiting
    assert worker.drain()["n_written"] == 1


class FailingSession:
    def __init__(self):
        self.calls, self.status = 0, 503

    def post(self, url, data, headers, timeout):
        self.calls += 1
        if self.status != 200:
            return FakeResponse(status_code=self.status)
        split = json.loads(data)["dataframe_split"]
        return FakeResponse(body={"predictions": [
            {"event_id": row[0], "narrative": "ok", "narrative_source": "llm"} for row in split["data"]
        ]})


def test_the_circuit_breaker_spaces_out_calls_to_a_failing_endpoint(cfg):
    store, session, clock = FakeStore(), FailingSession(), FakeClock()
    store.add("a1:1")
    endpoint = EndpointClient(
        "etf-narratives", timeout_ms=60_000, max_rows_per_request=16,
        breaker=CircuitBreaker(failures=3, retry_after_seconds=30, clock=clock),
        host="https://example.cloud.databricks.com", auth=lambda: {}, session=session,
    )
    worker = dispatcher(cfg, store, endpoint)
    for _ in range(10):
        worker.drain()
    assert session.calls == 3 and len(store.logs) == 3           # then silent: no calls and no log rows

    clock.now += 31
    session.status = 200
    assert worker.drain()["n_written"] == 1 and session.calls == 4


def test_the_handler_never_raises(cfg):
    class Broken(FakeStore):
        def load_pending_narratives(self, *args):
            raise RuntimeError("connection lost")

    store = Broken()
    log = dispatcher(cfg, store).drain()
    assert log["error"] == "RuntimeError: connection lost" and store.logs == [log]

    def broken_log(row):
        raise RuntimeError("log table unavailable")

    store = FakeStore()
    store.add("a1:1")
    store.log_narrative_drain = broken_log
    assert dispatcher(cfg, store).drain()["n_written"] == 1      # telemetry failing does not lose the narrative


def test_missing_tables_are_created_on_first_use(cfg):
    store = FakeStore(tables=False)
    dispatcher(cfg, store).drain()
    assert store.created


def test_predictions_are_matched_to_events_by_id():
    events = [
        {"event_id": "a1:1", "alert_id": "a1", "event_seq": 1, "etf_id": "E", "venue": "V", "alert_type": "T",
         "priority": 2, "committed_at": NOW, "payload": {}},
        {"event_id": "a2:1", "alert_id": "a2", "event_seq": 1, "etf_id": "E", "venue": "V", "alert_type": "T",
         "priority": 2, "committed_at": NOW, "payload": {}},
    ]
    predictions = [{"event_id": "a2:1", "narrative": "two", "narrative_source": "llm", "prompt_tokens": 12.0,
                    "generation_ms": float("nan"), "error": float("nan")}]
    (row,) = to_rows(events, predictions)                         # a1 was not answered: it stays pending
    assert row["event_id"] == "a2:1" and row["narrative"] == "two"
    assert row["prompt_tokens"] == 12 and isinstance(row["prompt_tokens"], int)
    assert row["generation_ms"] is None and row["error"] is None


# ---- contract with narrative-generation ---------------------------------------

def test_request_matches_the_narrative_contract_fixture():
    """What the dispatcher sends for alert events built by this directory's payload builder.

    narrative-generation tests its model against the same file. If this fails after a
    deliberate payload change, regenerate the fixture (see tests/helpers.py) and copy it across.
    """
    fixture = json.loads((FIXTURES / "narrative_request.json").read_text())
    assert json.loads(to_payload(to_request(narrative_events()))) == fixture
    payloads = [json.loads(row[1]) for row in fixture["dataframe_split"]["data"]]
    assert {p["event_type"] for p in payloads} == {"raised", "updated"}
    for payload in payloads:
        assert set(payload["quote"]) == {"bid", "ask", "bid_size", "ask_size"}
        assert set(payload["statistics"]) == {"bid_mean", "bid_std", "ask_mean", "ask_std", "n_obs"}
        assert payload["scores"]["anomaly_threshold"] == 0.62


def test_response_fixture_has_what_the_dispatcher_stores():
    events = [dict(event, committed_at=NOW) for event in narrative_events()]
    predictions = json.loads((FIXTURES / "narrative_response.json").read_text())["predictions"]
    rows = to_rows(events, predictions)
    assert [row["event_id"] for row in rows] == [event["event_id"] for event in events]
    assert {row["status"] for row in rows} == {COMPLETE}
    assert [row["narrative_source"] for row in rows] == ["llm", "llm", "template", "llm"]
    template = rows[2]
    assert template["error"] == "llm_timeout" and template["prompt_tokens"] is None
    assert all(row["narrative_version"] and row["llm_endpoint"] for row in rows)
