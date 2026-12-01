"""The scoring handler: one call per micro-batch.

  1. Load     source progress and rolling state from Lakebase
  2. Guard    drop rows already processed, dedup, order
  3. Features rolling statistics and features, in memory
  4. Score    rules endpoint, then anomaly endpoint
  5. Decide   alert lifecycle
  6. Commit   state, alerts, and progress in one Lakebase transaction
  7. Log      counts and per-step timings

`BatchProcessor.process` works on a pandas frame and has no Spark dependency, so
the whole handler can be tested with fakes. `process_batch(df, batch_id)` is the
`foreachBatch` entry point and runs the same code on any Spark runtime.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from etf_etl.alerts import bucket_start, decide
from etf_etl.config import Config
from etf_etl.features import QUOTE_COLUMNS, SCORING_COLUMNS, compute_features
from etf_etl.serving_client import CircuitBreaker, EndpointClient, EndpointUnavailable, LocalModel

# Columns the handler expects in each micro-batch.
BATCH_COLUMNS = [
    "event_id", "etf_id", "venue", "msg_type", "bid", "ask", "bid_size", "ask_size",
    "event_time_us", "source_partition", "source_offset", "source_ts_us",
]


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _align(output: pd.DataFrame, event_ids: pd.Series) -> pd.DataFrame:
    """Return endpoint output rows in the order of the request."""
    if list(output["event_id"]) == list(event_ids):
        return output.reset_index(drop=True)
    return output.set_index("event_id").loc[list(event_ids)].reset_index()


class BatchProcessor:
    def __init__(self, cfg: Config, lakebase=None, rules_client=None, model_client=None, local_rules=None):
        self.cfg = cfg
        scoring = cfg.scoring
        if lakebase is None:
            from etf_etl.lakebase import Lakebase

            lakebase = Lakebase(cfg.lakebase)
        self.lakebase = lakebase

        def client(endpoint_name: str) -> EndpointClient:
            breaker = CircuitBreaker(scoring.circuit_breaker.failures, scoring.circuit_breaker.retry_after_seconds)
            return EndpointClient(endpoint_name, scoring.timeout_ms, scoring.max_rows_per_request, breaker)

        self.rules_client = rules_client or (client(scoring.rules.endpoint_name) if scoring.rules.enabled else None)
        self.model_client = model_client or (client(scoring.model.endpoint_name) if scoring.model.enabled else None)
        self.local_rules = local_rules
        if self.local_rules is None and scoring.rules.enabled and scoring.rules.on_failure == "local_model":
            self.local_rules = LocalModel(
                cfg.qualified(scoring.rules.fallback_model), scoring.rules.fallback_alias, "rules_version"
            )
        self._checked_tables = False

    # ---- entry points ------------------------------------------------------

    def process_batch(self, df, batch_id: int) -> dict | None:
        """`foreachBatch` entry point."""
        start = time.perf_counter()
        rows = df.select(*BATCH_COLUMNS).toPandas()
        return self.process(rows, batch_id, ms_collect=_ms_since(start))

    def process(self, rows: pd.DataFrame, batch_id: int, ms_collect: float = 0.0) -> dict | None:
        if rows.empty:
            return None
        if not self._checked_tables:
            # etl_setup normally creates these; create them here if the pipeline got there first.
            if not self.lakebase.tables_exist():
                self.lakebase.create_tables()
            self._checked_tables = True
        if self.local_rules is not None:
            self.local_rules.ensure_loaded()     # keep the fallback warm and on the current alias

        started = time.perf_counter()
        self._errors: list[str] = []
        log = {
            "batch_id": int(batch_id), "n_rows": len(rows), "ms_collect": ms_collect,
            "n_skipped": 0, "n_quotes": 0, "n_scored": 0, "n_rule_flagged": 0, "n_model_flagged": 0,
            "n_events": 0, "n_suppressed": 0, "rules_mode": "none", "model_mode": "none",
        }

        # 1. Load progress, 2. guard --------------------------------------
        step = time.perf_counter()
        progress = self.lakebase.load_progress()
        high_water = rows["source_partition"].map(progress).fillna(-1)
        fresh = rows[rows["source_offset"] > high_water]
        log["n_skipped"] = len(rows) - len(fresh)
        fresh = fresh.drop_duplicates("event_id").sort_values(
            ["source_ts_us", "source_partition", "source_offset"], kind="stable", ignore_index=True
        )
        if fresh.empty:
            log["ms_load"] = _ms_since(step)
            return self._finish(log, started)

        new_progress = {int(p): int(o) for p, o in fresh.groupby("source_partition")["source_offset"].max().items()}
        log["min_source_ts"] = pd.to_datetime(fresh["source_ts_us"].min(), unit="us", utc=True)
        log["max_source_ts"] = pd.to_datetime(fresh["source_ts_us"].max(), unit="us", utc=True)

        quotes = fresh[fresh["msg_type"] == "QUOTE"].reset_index(drop=True)
        log["n_quotes"] = len(quotes)
        state = self.lakebase.load_feature_state(sorted(quotes["etf_id"].unique())) if len(quotes) else {}
        log["ms_load"] = _ms_since(step)

        # 3. Features ------------------------------------------------------
        step = time.perf_counter()
        quotes["event_time"] = quotes["event_time_us"] / 1e6
        result = compute_features(quotes[QUOTE_COLUMNS], state, self.cfg.features)
        scored = pd.concat([quotes, result.frame.drop(columns=["event_id"])], axis=1)
        scored = scored[scored["warm"]].reset_index(drop=True)
        log["n_scored"] = len(scored)
        log["ms_features"] = _ms_since(step)

        # 4. Score ---------------------------------------------------------
        frame = scored[SCORING_COLUMNS]
        step = time.perf_counter()
        log["rules_mode"] = self._score_rules(scored, frame)
        log["ms_rules"] = _ms_since(step)
        step = time.perf_counter()
        log["model_mode"] = self._score_model(scored, frame)
        log["ms_model"] = _ms_since(step)
        log["n_rule_flagged"] = int(scored["rule_alert"].sum())
        log["n_model_flagged"] = int(scored["model_alert"].sum())

        # 5. Decide --------------------------------------------------------
        step = time.perf_counter()
        events, alert_states = [], []
        flagged = scored[scored["rule_alert"] | scored["model_alert"]]
        if len(flagged):
            scored["event_time"] = pd.to_datetime(scored["event_time_us"], unit="us", utc=True)
            scored["source_ts"] = pd.to_datetime(scored["source_ts_us"], unit="us", utc=True)
            alerting = self.cfg.alerting
            earliest = pd.to_datetime(flagged["event_time_us"].min(), unit="us", utc=True).to_pydatetime()
            lookback = timedelta(minutes=alerting.bucket_minutes, seconds=alerting.cooldown_seconds)
            since = bucket_start(earliest, alerting.bucket_minutes) - lookback
            existing = self.lakebase.load_alert_state(sorted(flagged["etf_id"].unique()), since)
            decision = decide(scored, existing, alerting, int(batch_id))
            events, alert_states = decision.events, decision.states
            log["n_events"], log["n_suppressed"] = len(events), decision.n_suppressed
        log["ms_decide"] = _ms_since(step)

        # 6. Commit --------------------------------------------------------
        step = time.perf_counter()
        self.lakebase.commit(
            {key: state[key] for key in result.touched}, alert_states, events, new_progress
        )
        log["ms_commit"] = _ms_since(step)
        log["committed_at"] = datetime.now(timezone.utc)
        log["error"] = "; ".join(self._errors)[:1000] or None
        return self._finish(log, started)

    # ---- helpers -------------------------------------------------------------

    def _score_rules(self, scored: pd.DataFrame, frame: pd.DataFrame) -> str:
        scored["rule_alert"] = False
        scored["max_abs_z"] = 0.0
        scored["reason_codes"] = None
        scored["rules_version"] = None
        scored["scoring_mode"] = "none"
        if self.rules_client is None:
            return "disabled"
        if frame.empty:
            return "none"
        try:
            output, mode = self.rules_client.score(frame), "endpoint"
        except EndpointUnavailable as endpoint_error:
            self._errors.append(f"rules endpoint: {endpoint_error}")
            if self.local_rules is None:
                scored["scoring_mode"] = "unavailable"
                return "unavailable"
            try:
                output, mode = self.local_rules.score(frame), "local"
            except Exception as local_error:
                self._errors.append(f"rules fallback: {local_error}")
                scored["scoring_mode"] = "unavailable"
                return "unavailable"
        output = _align(output, frame["event_id"])
        scored["rule_alert"] = output["alert"].astype(bool).to_numpy()
        scored["max_abs_z"] = output["max_abs_z"].astype("float64").to_numpy()
        scored["reason_codes"] = output["reason_codes"].to_numpy()
        scored["rules_version"] = output["rules_version"].to_numpy()
        scored["scoring_mode"] = mode
        return mode

    def _score_model(self, scored: pd.DataFrame, frame: pd.DataFrame) -> str:
        scored["model_alert"] = False
        scored["anomaly_score"] = None
        scored["anomaly_threshold"] = None
        scored["shap_feature_names"] = None
        scored["shap_values"] = None
        scored["shap_reason_codes"] = None
        scored["model_version"] = None
        scored["model_unavailable"] = self.model_client is not None
        if self.model_client is None:
            return "disabled"
        if frame.empty:
            return "none"
        try:
            output = self.model_client.score(frame)
        except EndpointUnavailable as endpoint_error:
            self._errors.append(f"model endpoint: {endpoint_error}")
            return "unavailable"
        output = _align(output, frame["event_id"])
        scored["model_alert"] = output["is_anomaly"].astype(bool).to_numpy()
        scored["anomaly_score"] = output["anomaly_score"].astype("float64").to_numpy()
        if "threshold" in output:
            scored["anomaly_threshold"] = output["threshold"].astype("float64").to_numpy()
        scored["shap_feature_names"] = output["shap_feature_names"].to_numpy()
        scored["shap_values"] = output["shap_values"].to_numpy()
        scored["shap_reason_codes"] = output["reason_codes"].to_numpy()
        scored["model_version"] = output["model_version"].to_numpy()
        scored["model_unavailable"] = False
        return "endpoint"

    def _finish(self, log: dict, started: float) -> dict:
        log["ms_total"] = log.get("ms_collect", 0.0) + _ms_since(started)
        try:
            self.lakebase.log_batch(log)
        except Exception as error:      # telemetry must never fail a batch
            print(f"batch_log write failed: {error}")
        return log


_PROCESSORS: dict[str, BatchProcessor] = {}


def get_processor(config_json: str) -> BatchProcessor:
    """One processor per configuration, reused across micro-batches."""
    processor = _PROCESSORS.get(config_json)
    if processor is None:
        processor = _PROCESSORS[config_json] = BatchProcessor(Config.from_json(config_json))
    return processor
