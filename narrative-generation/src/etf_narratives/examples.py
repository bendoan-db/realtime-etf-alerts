"""Example alert event payloads, in the shape the pipeline stores them.

Used as the model's input example, by deployment validation, and by the
endpoint smoke test.
"""

from __future__ import annotations

import json

import pandas as pd

# The spread has widened without either side leaving its band: only the model alerts.
MODEL_ANOMALY_EVENT = {
    "event_id": "7c1e09a4b2d85f3e6a10:1", "alert_id": "7c1e09a4b2d85f3e6a10", "event_type": "raised", "event_seq": 1,
    "trigger_event_id": "q-1796073879795000",
    "etf_id": "ETF020", "venue": "XNAS", "alert_type": "MODEL_ANOMALY", "priority": 2,
    "quote": {"bid": 73.09, "ask": 73.12, "bid_size": 900.0, "ask_size": 1100.0},
    "statistics": {"bid_mean": 73.1, "bid_std": 0.0083, "ask_mean": 73.105, "ask_std": 0.0094, "n_obs": 1513},
    "scores": {"bid_z": -1.2, "ask_z": 1.6, "anomaly_score": 0.81, "anomaly_threshold": 0.62},
    "features": {
        "bid_z": -1.2, "ask_z": 1.6, "spread_bps": 4.1, "spread_ratio": 6.2, "mid_ret_bps": 0.2, "ret_z": 0.3,
        "venue_dispersion_bps": 0.4, "quote_gap_s": 0.7, "size_imbalance": -0.1,
    },
    "reason_codes": [],
    "shap_reason_codes": ["spread_ratio=6.2 (+4.09)", "ask_z=1.6 (+0.31)", "bid_z=-1.2 (+0.22)"],
    "shap_values": {"bid_z": 0.22, "ask_z": 0.31, "spread_ratio": 4.09, "ret_z": -0.05, "venue_dispersion_bps": -0.02},
    "rules_version": "catalog.schema.etf_rules_model/2", "model_version": "catalog.schema.etf_anomaly_model/2",
    "scoring_mode": "endpoint", "model_unavailable": False,
    "linked_event_ids": ["q-1796073879795000"], "occurrences_in_batch": 1,
    "bucket_start": "2026-11-30T21:20:00Z", "event_time": "2026-11-30T21:24:39.795Z",
    "trigger_source_ts": "2026-11-30T21:24:39.800Z", "batch_id": 3401,
}

# Both sides jump five standard deviations: the rule alerts at priority 1 and the model agrees.
RULE_BREACH_EVENT = {
    "event_id": "a41f5c09e7d2b8306f1c:1", "alert_id": "a41f5c09e7d2b8306f1c", "event_type": "raised", "event_seq": 1,
    "trigger_event_id": "q-1796073881120000",
    "etf_id": "ETF007", "venue": "ARCX", "alert_type": "PRICE_BAND_BREACH", "priority": 1,
    "quote": {"bid": 101.0, "ask": 101.05, "bid_size": 500.0, "ask_size": 700.0},
    "statistics": {"bid_mean": 100.0, "bid_std": 0.2, "ask_mean": 100.05, "ask_std": 0.2, "n_obs": 2210},
    "scores": {"bid_z": 5.0, "ask_z": 5.0, "anomaly_score": 0.74, "anomaly_threshold": 0.62},
    "features": {
        "bid_z": 5.0, "ask_z": 5.0, "spread_bps": 4.9, "spread_ratio": 1.0, "mid_ret_bps": 99.0, "ret_z": 9.1,
        "venue_dispersion_bps": 80.0, "quote_gap_s": 0.6, "size_imbalance": -0.17,
    },
    "reason_codes": [
        "bid 101.0000 is 5.0σ above rolling mean 100.0000 (σ 0.2000, n 2210)",
        "ask 101.0500 is 5.0σ above rolling mean 100.0500 (σ 0.2000, n 2210)",
    ],
    "shap_reason_codes": ["venue_dispersion_bps=80 (+3.10)", "ret_z=9.1 (+2.20)", "bid_z=5 (+1.90)"],
    "shap_values": {"bid_z": 1.9, "ask_z": 1.7, "spread_ratio": -0.2, "ret_z": 2.2, "venue_dispersion_bps": 3.1},
    "rules_version": "catalog.schema.etf_rules_model/2", "model_version": "catalog.schema.etf_anomaly_model/2",
    "scoring_mode": "endpoint", "model_unavailable": False,
    "linked_event_ids": ["q-1796073881120000"], "occurrences_in_batch": 1,
    "bucket_start": "2026-11-30T21:20:00Z", "event_time": "2026-11-30T21:24:41.120Z",
    "trigger_source_ts": "2026-11-30T21:24:41.125Z", "batch_id": 3402,
}

EXAMPLE_EVENTS = [MODEL_ANOMALY_EVENT, RULE_BREACH_EVENT]


def to_request_frame(events: list[dict]) -> pd.DataFrame:
    """The request the pipeline sends: one row per alert event, payload as a JSON string."""
    return pd.DataFrame({
        "event_id": [event["event_id"] for event in events],
        "payload": [json.dumps(event) for event in events],
    })


def example_input() -> pd.DataFrame:
    return to_request_frame(EXAMPLE_EVENTS)
