"""Narrative dispatch: ask the narrative endpoint to explain alert events.

The alert event log is the queue. A narrative is pending when an eligible alert
event has no row in `alert_narratives`; nothing is enqueued by the scoring flow.
One `drain()`:

  1. Select  pending events, most severe first, then oldest
  2. Post    their payloads to the narrative endpoint in one request
  3. Insert  one row per returned narrative
  4. Log     counts, timings, and any error

`drain()` runs off the alert path, in its own flow with its own Lakebase
connection, and never raises: a failing narrative step must not fail the
pipeline update that the scoring flow runs in.
"""

from __future__ import annotations

import json
import math
import time

import pandas as pd

from etf_etl.config import Config
from etf_etl.serving_client import CircuitBreaker, EndpointClient, EndpointUnavailable

COMPLETE, FAILED = "complete", "failed"
MAX_ERROR_LENGTH = 1000


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _value(value):
    """A response value with "missing" normalized to None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _count(value) -> int | None:
    value = _value(value)
    return None if value is None else int(value)


def to_request(events: list[dict]) -> pd.DataFrame:
    """The narrative endpoint's request: one row per alert event, payload as a JSON string."""
    return pd.DataFrame({
        "event_id": [event["event_id"] for event in events],
        "payload": [
            event["payload"] if isinstance(event["payload"], str) else json.dumps(event["payload"])
            for event in events
        ],
    })


def to_rows(events: list[dict], predictions: list[dict]) -> list[dict]:
    """`alert_narratives` rows for the events the endpoint answered."""
    answered = {str(p.get("event_id")): p for p in predictions}
    rows = []
    for event in events:
        prediction = answered.get(event["event_id"])
        if prediction is None:
            continue                    # stays pending; the next drain asks again
        narrative = _value(prediction.get("narrative"))
        error = _value(prediction.get("error"))
        rows.append({
            "event_id": event["event_id"], "alert_id": event["alert_id"], "event_seq": event["event_seq"],
            "etf_id": event["etf_id"], "venue": event["venue"], "alert_type": event["alert_type"],
            "priority": event["priority"],
            "status": COMPLETE if narrative else FAILED,
            "narrative": narrative or None,
            "narrative_source": _value(prediction.get("narrative_source")),
            "narrative_version": _value(prediction.get("narrative_version")),
            "llm_endpoint": _value(prediction.get("llm_endpoint")),
            "prompt_tokens": _count(prediction.get("prompt_tokens")),
            "completion_tokens": _count(prediction.get("completion_tokens")),
            "generation_ms": _value(prediction.get("generation_ms")),
            "error": str(error)[:MAX_ERROR_LENGTH] if error else None,
            "alert_committed_at": event["committed_at"],
        })
    return rows


class NarrativeDispatcher:
    def __init__(self, cfg: Config, lakebase=None, client=None):
        self.cfg = cfg
        self.settings = cfg.narratives
        if lakebase is None:
            from etf_etl.lakebase import Lakebase

            lakebase = Lakebase(cfg.lakebase)          # a connection of its own, not the scoring handler's
        self.lakebase = lakebase
        if client is None:
            breaker = cfg.scoring.circuit_breaker
            client = EndpointClient(
                self.settings.endpoint_name,
                timeout_ms=int(self.settings.timeout_seconds * 1000),
                max_rows_per_request=self.settings.max_alerts_per_request,
                breaker=CircuitBreaker(breaker.failures, breaker.retry_after_seconds),
            )
        self.client = client
        self._checked_tables = False

    def drain(self) -> dict | None:
        """Narrate pending alert events once. Returns the log row, or None if there was nothing to do."""
        started = time.perf_counter()
        log = {"n_pending": 0, "n_written": 0, "n_llm": 0, "n_template": 0, "n_failed": 0}
        try:
            return self._drain(log, started)
        except Exception as error:      # never let a narrative problem reach the pipeline
            log["error"] = f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH]
            print(f"narrative drain failed: {log['error']}")
            return self._finish(log, started)

    def _drain(self, log: dict, started: float) -> dict | None:
        breaker = getattr(self.client, "breaker", None)
        if breaker is not None and not breaker.allow():
            return None                 # the endpoint is failing; wait for the breaker's retry
        if not self._checked_tables:
            # etl_setup normally creates these; create them here if the pipeline got there first.
            if not self.lakebase.narrative_tables_exist():
                self.lakebase.create_tables()
            self._checked_tables = True

        step = time.perf_counter()
        events = self.lakebase.load_pending_narratives(
            list(self.settings.events), list(self.settings.priorities),
            self.settings.max_age_minutes, self.settings.max_alerts_per_request,
        )
        log["ms_select"] = _ms_since(step)
        if not events:
            return None
        log["n_pending"] = len(events)

        step = time.perf_counter()
        try:
            predictions = self.client.score(to_request(events)).to_dict("records")
        except EndpointUnavailable as error:
            log["ms_endpoint"] = _ms_since(step)
            log["error"] = f"narrative endpoint: {error}"[:MAX_ERROR_LENGTH]
            return self._finish(log, started)          # nothing written: the events stay pending
        log["ms_endpoint"] = _ms_since(step)

        rows = to_rows(events, predictions)
        log["n_written"] = self.lakebase.write_narratives(rows)
        log["n_llm"] = sum(row["narrative_source"] == "llm" for row in rows)
        log["n_template"] = sum(row["narrative_source"] == "template" for row in rows)
        log["n_failed"] = sum(row["status"] == FAILED for row in rows)
        return self._finish(log, started)

    def _finish(self, log: dict, started: float) -> dict:
        log["ms_total"] = _ms_since(started)
        try:
            self.lakebase.log_narrative_drain(log)
        except Exception as error:      # telemetry must never fail a drain
            print(f"narrative_log write failed: {error}")
        return log


_DISPATCHERS: dict[str, NarrativeDispatcher] = {}


def get_dispatcher(config_json: str) -> NarrativeDispatcher:
    """One dispatcher per configuration, reused across heartbeats."""
    dispatcher = _DISPATCHERS.get(config_json)
    if dispatcher is None:
        dispatcher = _DISPATCHERS[config_json] = NarrativeDispatcher(Config.from_json(config_json))
    return dispatcher
