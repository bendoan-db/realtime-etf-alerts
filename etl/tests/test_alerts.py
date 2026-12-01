import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from etf_etl.alerts import MODEL_ALERT, RULE_ALERT, alert_id_for, bucket_start, decide, rule_priority
from etf_etl.config import AlertingConfig
from etf_etl.features import FEATURE_COLUMNS

CFG = AlertingConfig(
    bucket_minutes=5, cooldown_seconds=120, priority_by_abs_z={1: 4.0, 2: 3.0, 3: 2.0}, model_alert_priority=2
)
T0 = datetime(2026, 11, 12, 14, 30, tzinfo=timezone.utc)      # a bucket boundary


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def quote(event_id, seconds, z=0.0, rule=None, model=False, etf="ETF001", venue="XNAS") -> dict:
    row = {
        "event_id": event_id, "etf_id": etf, "venue": venue,
        "event_time": pd.Timestamp(at(seconds)), "source_ts": pd.Timestamp(at(seconds + 0.05)),
        "rule_alert": abs(z) >= 2 if rule is None else rule, "max_abs_z": abs(z), "bid_z": z, "ask_z": z,
        "reason_codes": [f"bid is {abs(z):.1f}σ away"] if abs(z) >= 2 else [],
        "rules_version": "cat.sch.etf_rules_model/1", "scoring_mode": "endpoint",
        "model_alert": model, "anomaly_score": 0.9 if model else 0.4,
        "shap_feature_names": ["spread_ratio", "ask_z"] if model else None,
        "shap_values": [0.31, 0.08] if model else None,
        "shap_reason_codes": ["spread_ratio=6.2 (+0.31)"] if model else None,
        "model_version": "cat.sch.etf_anomaly_model/3", "model_unavailable": False,
    }
    row.update({name: 0.5 for name in FEATURE_COLUMNS if name not in row})
    return row


def run(rows, existing=(), batch_id=1):
    return decide(pd.DataFrame(rows), list(existing), CFG, batch_id)


def test_priority_ladder():
    ladder = CFG.priority_by_abs_z
    assert [rule_priority(z, ladder) for z in (2.0, 2.9, 3.0, 3.9, 4.0, 25.0)] == [3, 3, 2, 2, 1, 1]
    assert rule_priority(1.5, ladder) == 3              # below every rung: least severe


def test_buckets_and_ids():
    assert bucket_start(at(299.9), 5) == T0
    assert bucket_start(at(300), 5) == at(300)
    same = alert_id_for("ETF001", "XNAS", RULE_ALERT, T0)
    assert same == alert_id_for("ETF001", "XNAS", RULE_ALERT, T0) and len(same) == 20
    assert same != alert_id_for("ETF001", "XNAS", MODEL_ALERT, T0)
    assert same != alert_id_for("ETF001", "ARCX", RULE_ALERT, T0)


def test_unflagged_quotes_produce_nothing():
    decision = run([quote("q1", 10, z=1.0)])
    assert decision.events == [] and decision.states == []


def test_first_flagged_quote_raises_an_alert():
    decision = run([quote("q1", 10, z=2.5)])
    (event,), (state,) = decision.events, decision.states
    assert event["event_type"] == "raised" and event["event_seq"] == 1 and event["priority"] == 3
    assert event["event_id"] == f"{state.alert_id}:1"
    assert state.alert_id == alert_id_for("ETF001", "XNAS", RULE_ALERT, T0)
    assert state.occurrence_count == 1 and state.cooldown_until == at(130)
    payload = event["payload"]
    assert payload["trigger_event_id"] == "q1" and payload["linked_event_ids"] == ["q1"]
    assert payload["scores"] == {"bid_z": 2.5, "ask_z": 2.5, "anomaly_score": 0.4, "anomaly_threshold": None}
    assert set(payload["features"]) == set(FEATURE_COLUMNS)
    assert payload["shap_values"] is None and payload["reason_codes"]
    json.dumps(payload)                                  # must be JSON-serializable


def test_payload_carries_the_quote_and_what_it_was_scored_against():
    """Enough to explain the alert from its payload alone; the narrative step relies on it."""
    import numpy as np

    row = quote("q1", 10, z=2.5)
    row.update(
        bid=101.0, ask=101.05, bid_size=500.0, ask_size=700.0,
        bid_mean=100.0, bid_std=0.4, ask_mean=100.05, ask_std=0.4, n_obs=np.int64(812), anomaly_threshold=0.62,
    )
    payload = run([row]).events[0]["payload"]
    assert payload["quote"] == {"bid": 101.0, "ask": 101.05, "bid_size": 500.0, "ask_size": 700.0}
    assert payload["statistics"] == {"bid_mean": 100.0, "bid_std": 0.4, "ask_mean": 100.05, "ask_std": 0.4, "n_obs": 812}
    assert payload["scores"]["anomaly_threshold"] == 0.62
    json.dumps(payload, allow_nan=False)


def test_payload_fields_missing_from_the_scored_frame_are_null():
    payload = run([quote("q1", 10, z=2.5)]).events[0]["payload"]
    assert payload["quote"] == {"bid": None, "ask": None, "bid_size": None, "ask_size": None}
    assert set(payload["statistics"].values()) == {None}


def test_one_event_per_alert_per_batch():
    decision = run([quote("q1", 10, z=2.5), quote("q2", 11, z=4.5), quote("q3", 12, z=2.1)])
    (event,), (state,) = decision.events, decision.states
    assert event["event_type"] == "raised" and event["priority"] == 1
    assert event["payload"]["trigger_event_id"] == "q2"          # the most severe quote
    assert event["payload"]["occurrences_in_batch"] == 3
    assert state.occurrence_count == 3 and decision.n_suppressed == 2


def test_repeats_are_counted_and_escalations_are_reported():
    first = run([quote("q1", 10, z=2.5)])
    repeat = run([quote("q2", 20, z=2.6)], existing=first.states, batch_id=2)
    assert repeat.events == [] and repeat.states[0].occurrence_count == 2

    escalation = run([quote("q3", 30, z=3.5)], existing=repeat.states, batch_id=3)
    (event,) = escalation.events
    assert event["event_type"] == "updated" and event["event_seq"] == 2 and event["priority"] == 2
    assert escalation.states[0].max_priority == 2 and escalation.states[0].last_batch_id == 3

    milder = run([quote("q4", 40, z=2.2)], existing=escalation.states, batch_id=4)
    assert milder.events == [] and milder.states[0].max_priority == 2


def test_occurrences_during_cooldown_join_the_open_alert():
    first = run([quote("q1", 290, z=2.5)])                        # late in the first bucket
    joined = run([quote("q2", 320, z=2.5)], existing=first.states, batch_id=2)   # next bucket, within cooldown
    assert joined.events == []
    (state,) = joined.states
    assert state.alert_id == first.states[0].alert_id and state.occurrence_count == 2
    assert state.last_fired == at(320)
    assert state.cooldown_until == at(410)                        # not extended by the joining occurrence


def test_a_severe_occurrence_during_cooldown_escalates_the_open_alert():
    first = run([quote("q1", 290, z=2.5)])
    spike = run([quote("q2", 320, z=9.0)], existing=first.states, batch_id=2)
    (event,) = spike.events
    assert event["event_type"] == "updated" and event["priority"] == 1
    assert event["alert_id"] == first.states[0].alert_id


def test_a_new_alert_is_raised_once_the_cooldown_has_passed():
    first = run([quote("q1", 290, z=2.5)])
    later = run([quote("q2", 420, z=2.5)], existing=first.states, batch_id=2)
    (event,) = later.events
    assert event["event_type"] == "raised"
    assert event["alert_id"] == alert_id_for("ETF001", "XNAS", RULE_ALERT, at(300))


def test_a_condition_that_never_stops_still_raises_one_alert_per_bucket():
    states, raised = [], []
    for second in range(0, 1500, 15):                             # a breach every 15 seconds for 25 minutes
        decision = run([quote(f"q{second}", second, z=2.5)], existing=states, batch_id=second)
        merged = {s.alert_id: s for s in states}
        merged.update({s.alert_id: s for s in decision.states})
        states = list(merged.values())
        raised += [e for e in decision.events if e["event_type"] == "raised"]
    assert len(raised) == 5
    assert len({e["alert_id"] for e in raised}) == 5


def test_rule_and_model_alerts_are_independent():
    decision = run([quote("q1", 10, z=3.2, model=True)])
    by_type = {e["alert_type"]: e for e in decision.events}
    assert set(by_type) == {RULE_ALERT, MODEL_ALERT}
    assert by_type[RULE_ALERT]["priority"] == 2 and by_type[MODEL_ALERT]["priority"] == 2
    model_payload = by_type[MODEL_ALERT]["payload"]
    assert model_payload["shap_values"] == {"spread_ratio": 0.31, "ask_z": 0.08}
    assert model_payload["shap_reason_codes"] == ["spread_ratio=6.2 (+0.31)"]
    assert model_payload["reason_codes"] == by_type[RULE_ALERT]["payload"]["reason_codes"]


def test_model_alert_without_a_rule_breach():
    decision = run([quote("q1", 10, z=1.2, model=True)])
    (event,) = decision.events
    assert event["alert_type"] == MODEL_ALERT and event["payload"]["reason_codes"] == []


def test_keys_do_not_interfere():
    decision = run([quote("q1", 10, z=2.5), quote("q2", 11, z=2.5, venue="ARCX"), quote("q3", 12, z=2.5, etf="ETF002")])
    assert len(decision.events) == 3 and len({e["alert_id"] for e in decision.events}) == 3


@pytest.mark.parametrize("value", [float("nan"), None])
def test_missing_scores_are_serialized_as_null(value):
    row = quote("q1", 10, z=2.5)
    row["anomaly_score"] = value
    payload = run([row]).events[0]["payload"]
    assert payload["scores"]["anomaly_score"] is None
    json.dumps(payload, allow_nan=False)
