"""The scoring handler end to end, against an in-memory stand-in for Lakebase and fake endpoints."""

import copy

import pandas as pd
import pytest

from etf_etl.alerts import MODEL_ALERT, RULE_ALERT
from etf_etl.features import FEATURE_COLUMNS, SCORING_COLUMNS, replay
from etf_etl.scoring import BATCH_COLUMNS, BatchProcessor
from etf_etl.serving_client import EndpointUnavailable
from helpers import START_TICK, simulated_batch


class FakeLakebase:
    def __init__(self, tables=True):
        self.tables, self.created = tables, False
        self.progress, self.features, self.alerts, self.events = {}, {}, {}, {}
        self.batch_logs, self.commits = [], 0

    def tables_exist(self):
        return self.tables

    def create_tables(self):
        self.tables = self.created = True

    def load_progress(self):
        return dict(self.progress)

    def load_feature_state(self, etf_ids):
        return {k: copy.copy(v) for k, v in self.features.items() if k[0] in etf_ids}

    def load_alert_state(self, etf_ids, since):
        return [copy.copy(a) for a in self.alerts.values() if a.etf_id in etf_ids and a.bucket_start >= since]

    def commit(self, feature_state, alert_states, events, progress):
        self.commits += 1
        self.features.update({k: copy.copy(v) for k, v in feature_state.items()})
        self.alerts.update({a.alert_id: copy.copy(a) for a in alert_states})
        for event in events:
            self.events.setdefault(event["event_id"], event)
        for partition, offset in progress.items():
            self.progress[partition] = max(self.progress.get(partition, -1), offset)

    def log_batch(self, row):
        self.batch_logs.append(row)


class FakeRules:
    """Contract-shaped rules output: alert when a z-score reaches 2."""
    version = "cat.sch.etf_rules_model/1"

    def __init__(self):
        self.frames = []

    def ensure_loaded(self):
        return True

    def score(self, frame, params=None):
        self.frames.append(frame)
        z = frame[["bid_z", "ask_z"]].abs().max(axis=1)
        return pd.DataFrame({
            "event_id": frame["event_id"], "alert": z >= 2.0, "bid_z": frame["bid_z"], "ask_z": frame["ask_z"],
            "breaches": [["BID_ABOVE"] if a else [] for a in z >= 2.0], "max_abs_z": z,
            "reason_codes": [[f"{v:.1f}σ"] if v >= 2.0 else [] for v in z], "rules_version": self.version,
        })


class FakeModel:
    """Contract-shaped anomaly output: flag wide spreads and dislocated venues."""

    def score(self, frame, params=None):
        flagged = (frame["spread_ratio"] > 3.0) | (frame["venue_dispersion_bps"].abs() > 15.0)
        return pd.DataFrame({
            "event_id": frame["event_id"], "is_anomaly": flagged, "anomaly_score": flagged * 0.4 + 0.5,
            "threshold": 0.7,
            "shap_feature_names": [FEATURE_COLUMNS if f else None for f in flagged],
            "shap_values": [[0.1] * len(FEATURE_COLUMNS) if f else None for f in flagged],
            "shap_base_value": 0.0,
            "reason_codes": [["spread_ratio=6.2 (+0.31)"] if f else [] for f in flagged],
            "model_version": "cat.sch.etf_anomaly_model/3",
        })


class Unavailable:
    def score(self, frame, params=None):
        raise EndpointUnavailable("endpoint down")


@pytest.fixture
def fast_cfg(cfg):
    """Shorter warm-up, and no in-process fallback unless a test supplies one."""
    rules = cfg.scoring.rules.model_copy(update={"on_failure": "skip"})
    return cfg.model_copy(update={
        "features": cfg.features.model_copy(update={"min_observations": 20}),
        "scoring": cfg.scoring.model_copy(update={"rules": rules}),
    })


def processor(cfg, lakebase=None, rules=None, model=None, local=None) -> BatchProcessor:
    return BatchProcessor(
        cfg, lakebase=lakebase or FakeLakebase(), rules_client=rules or FakeRules(),
        model_client=model or FakeModel(), local_rules=local,
    )


def run_seconds(proc, cfg, seconds, first_tick=START_TICK):
    """Feed `seconds` of simulated quotes to the handler in one-second micro-batches."""
    logs = []
    for i in range(seconds):
        batch = simulated_batch(cfg.simulator, first_tick + i * 10, 10)
        logs.append(proc.process(batch[BATCH_COLUMNS], batch_id=i))
    return logs


def test_batches_are_scored_and_committed(fast_cfg):
    proc = processor(fast_cfg)
    logs = run_seconds(proc, fast_cfg, 60)
    lakebase = proc.lakebase
    assert lakebase.commits == 60 and len(lakebase.batch_logs) == 60
    assert set(lakebase.progress) == {0, 1, 2, 3}
    assert len(lakebase.features) == fast_cfg.simulator.n_etfs * len(fast_cfg.simulator.venues)
    assert sum(s.n_obs for s in lakebase.features.values()) == sum(log["n_quotes"] for log in logs)
    assert logs[0]["n_scored"] == 0 and logs[-1]["n_scored"] > 100          # warm-up, then scoring
    assert logs[-1]["rules_mode"] == "endpoint" and logs[-1]["model_mode"] == "endpoint"
    assert logs[-1]["error"] is None
    assert list(proc.rules_client.frames[-1].columns) == SCORING_COLUMNS
    raised = [e for e in lakebase.events.values() if e["event_type"] == "raised"]
    assert raised and {e["alert_type"] for e in raised} <= {RULE_ALERT, MODEL_ALERT}
    assert len(lakebase.alerts) == len(raised)
    for key in ("ms_load", "ms_features", "ms_rules", "ms_model", "ms_decide", "ms_commit", "ms_total"):
        assert logs[-1][key] >= 0


def test_a_replayed_batch_changes_nothing(fast_cfg):
    proc = processor(fast_cfg)
    run_seconds(proc, fast_cfg, 40)
    lakebase = proc.lakebase
    before = (copy.deepcopy(lakebase.features), dict(lakebase.progress), set(lakebase.events), lakebase.commits)

    batch = simulated_batch(fast_cfg.simulator, START_TICK + 390, 10)       # the last batch again
    log = proc.process(batch[BATCH_COLUMNS], batch_id=40)
    assert log["n_skipped"] == len(batch) and log["n_quotes"] == 0
    assert (lakebase.features, lakebase.progress, set(lakebase.events), lakebase.commits) == before


def test_only_the_unseen_part_of_an_overlapping_batch_is_processed(fast_cfg):
    proc = processor(fast_cfg)
    run_seconds(proc, fast_cfg, 5)
    overlapping = simulated_batch(fast_cfg.simulator, START_TICK + 45, 10)  # half old, half new
    log = proc.process(overlapping[BATCH_COLUMNS], batch_id=5)
    assert 0 < log["n_skipped"] < len(overlapping)
    assert log["n_quotes"] == len(overlapping) - log["n_skipped"]

    reference = processor(fast_cfg)                                         # the same quotes, never replayed
    run_seconds(reference, fast_cfg, 5)
    unseen = simulated_batch(fast_cfg.simulator, START_TICK + 50, 5)
    reference.process(unseen[BATCH_COLUMNS], batch_id=5)
    assert reference.lakebase.features == proc.lakebase.features


def test_duplicates_within_a_batch_are_processed_once(fast_cfg):
    batch = simulated_batch(fast_cfg.simulator, START_TICK, 10)
    proc = processor(fast_cfg)
    log = proc.process(pd.concat([batch, batch], ignore_index=True)[BATCH_COLUMNS], batch_id=0)
    assert log["n_quotes"] == len(batch)
    assert sum(s.n_obs for s in proc.lakebase.features.values()) == len(batch)


def test_alert_payload_features_equal_an_offline_replay(fast_cfg):
    """What the stream serves is what the feature-table job publishes."""
    proc = processor(fast_cfg)
    run_seconds(proc, fast_cfg, 60)
    history = simulated_batch(fast_cfg.simulator, START_TICK, 600)
    history = history.sort_values(["source_ts_us", "source_partition", "source_offset"], kind="stable", ignore_index=True)
    history["event_time"] = history["event_time_us"] / 1e6
    offline = replay(history, fast_cfg.features).set_index("event_id")
    events = list(proc.lakebase.events.values())
    assert len(events) > 20
    for event in events:
        payload = event["payload"]
        expected = offline.loc[payload["trigger_event_id"]]
        for name in FEATURE_COLUMNS:
            assert payload["features"][name] == pytest.approx(expected[name], rel=1e-9, abs=1e-12)


def test_alert_payloads_carry_the_quote_statistics_and_model_threshold(fast_cfg):
    proc = processor(fast_cfg)
    run_seconds(proc, fast_cfg, 60)
    history = simulated_batch(fast_cfg.simulator, START_TICK, 600).set_index("event_id")
    events = list(proc.lakebase.events.values())
    assert events
    for event in events:
        payload = event["payload"]
        quote = history.loc[payload["trigger_event_id"]]
        assert payload["quote"] == {
            "bid": quote["bid"], "ask": quote["ask"], "bid_size": quote["bid_size"], "ask_size": quote["ask_size"],
        }
        statistics = payload["statistics"]
        assert statistics["n_obs"] >= fast_cfg.features.min_observations and statistics["bid_std"] > 0
        z = (quote["bid"] - statistics["bid_mean"]) / statistics["bid_std"]
        assert payload["scores"]["bid_z"] == pytest.approx(z, rel=1e-6, abs=1e-6)
        assert payload["scores"]["anomaly_threshold"] == 0.7      # what the anomaly endpoint returned


def test_rules_fall_back_to_the_in_process_model(fast_cfg):
    local = FakeRules()
    local.version = "cat.sch.etf_rules_model/1 (local)"
    proc = processor(fast_cfg, rules=Unavailable(), local=local)
    logs = run_seconds(proc, fast_cfg, 45)
    assert logs[-1]["rules_mode"] == "local"
    assert logs[-1]["error"] == "rules endpoint: endpoint down"
    rule_events = [e for e in proc.lakebase.events.values() if e["alert_type"] == RULE_ALERT]
    assert rule_events
    assert {e["payload"]["scoring_mode"] for e in rule_events} == {"local"}
    assert {e["payload"]["rules_version"] for e in rule_events} == {local.version}


def test_without_a_fallback_rule_alerts_stop_but_state_keeps_moving(fast_cfg):
    proc = processor(fast_cfg, rules=Unavailable())
    logs = run_seconds(proc, fast_cfg, 45)
    assert logs[-1]["rules_mode"] == "unavailable" and logs[-1]["n_rule_flagged"] == 0
    assert not [e for e in proc.lakebase.events.values() if e["alert_type"] == RULE_ALERT]
    assert proc.lakebase.commits == 45 and proc.lakebase.features


def test_an_unavailable_model_is_recorded_on_rule_alerts(fast_cfg):
    proc = processor(fast_cfg, model=Unavailable())
    logs = run_seconds(proc, fast_cfg, 45)
    assert logs[-1]["model_mode"] == "unavailable"
    assert logs[-1]["error"] == "model endpoint: endpoint down"
    events = list(proc.lakebase.events.values())
    assert events and {e["alert_type"] for e in events} == {RULE_ALERT}
    assert all(e["payload"]["model_unavailable"] for e in events)
    assert all(e["payload"]["shap_values"] is None for e in events)
    assert all(e["payload"]["scores"]["anomaly_threshold"] is None for e in events)


def test_model_alerts_carry_shap_values(fast_cfg):
    # Make anomalies frequent so the short run contains some.
    anomalies = fast_cfg.simulator.anomalies.model_copy(update={"probability": 0.6})
    cfg = fast_cfg.model_copy(update={"simulator": fast_cfg.simulator.model_copy(update={"anomalies": anomalies})})
    proc = processor(cfg)
    slot_start = (START_TICK // 3000) * 3000                                # align to a 300-second slot
    run_seconds(proc, cfg, 300, first_tick=slot_start)
    model_events = [e for e in proc.lakebase.events.values() if e["alert_type"] == MODEL_ALERT]
    assert model_events
    for event in model_events:
        payload = event["payload"]
        assert set(payload["shap_values"]) == set(FEATURE_COLUMNS)
        assert payload["shap_reason_codes"] and payload["model_version"] and not payload["model_unavailable"]


def test_other_message_types_advance_progress_without_being_scored(fast_cfg):
    batch = simulated_batch(fast_cfg.simulator, START_TICK, 10)
    batch["msg_type"] = "TRADE"
    proc = processor(fast_cfg)
    log = proc.process(batch[BATCH_COLUMNS], batch_id=0)
    assert log["n_quotes"] == 0 and proc.lakebase.features == {}
    assert sum(1 for _ in proc.lakebase.progress) == batch["source_partition"].nunique()


def test_empty_batches_are_ignored(fast_cfg):
    proc = processor(fast_cfg)
    assert proc.process(pd.DataFrame(columns=BATCH_COLUMNS), batch_id=0) is None
    assert proc.lakebase.commits == 0 and proc.lakebase.batch_logs == []


def test_missing_tables_are_created_on_first_use(fast_cfg):
    lakebase = FakeLakebase(tables=False)
    run_seconds(processor(fast_cfg, lakebase=lakebase), fast_cfg, 1)
    assert lakebase.created


def test_a_failing_log_write_does_not_fail_the_batch(fast_cfg):
    proc = processor(fast_cfg)

    def broken(row):
        raise RuntimeError("log table unavailable")
    proc.lakebase.log_batch = broken
    assert run_seconds(proc, fast_cfg, 2)[-1]["n_quotes"] > 0
    assert proc.lakebase.commits == 2
