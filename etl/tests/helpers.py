"""Shared test helpers."""
import json
from pathlib import Path

import pandas as pd

from etf_etl import simulator

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
FIXTURES = Path(__file__).parent / "fixtures"
START_TICK = 18_000_000_000          # an arbitrary 100 ms tick, well after the epoch


def ticks_frame(first_tick: int, count: int) -> pd.DataFrame:
    ticks = pd.DataFrame({"tick": range(first_tick, first_tick + count)})
    ticks["source_ts"] = pd.to_datetime(ticks["tick"] * 100, unit="ms")
    return ticks


def parse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """What the pipeline's parse + validation does, for the handler's input columns."""
    rows = []
    for value, partition, offset, source_ts in raw.itertuples(index=False):
        record = json.loads(value)
        try:
            event_time = pd.Timestamp(record["event_time"])
        except ValueError:
            continue
        if not (record.get("bid", 0) > 0 and record["ask"] >= record["bid"]):
            continue
        rows.append({
            "event_id": record["event_id"], "etf_id": record["etf_id"], "venue": record["venue"],
            "msg_type": record["msg_type"], "bid": float(record["bid"]), "ask": float(record["ask"]),
            "bid_size": float(record["bid_size"]), "ask_size": float(record["ask_size"]),
            "event_time_us": int(event_time.value // 1000),
            "source_partition": int(partition), "source_offset": int(offset),
            "source_ts_us": int(pd.Timestamp(source_ts).value // 1000),
        })
    return pd.DataFrame(rows)


def simulated_batch(sim, first_tick: int, count: int) -> pd.DataFrame:
    return parse_raw(simulator.generate_quotes(ticks_frame(first_tick, count), sim))


# ---- narrative contract ------------------------------------------------------

def _scored_quote(event_id, seconds, etf, venue, quote, statistics, bid_z, ask_z, rule_codes, model, features) -> dict:
    """One scored quote, with every column the alert payload is built from."""
    from datetime import datetime, timedelta, timezone

    from etf_etl.features import FEATURE_COLUMNS

    moment = datetime(2026, 11, 30, 21, 20, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    names = ["bid_z", "ask_z", "spread_ratio", "ret_z", "venue_dispersion_bps"]
    row = {
        "event_id": event_id, "etf_id": etf, "venue": venue,
        "event_time": pd.Timestamp(moment), "source_ts": pd.Timestamp(moment + timedelta(milliseconds=5)),
        "bid": quote[0], "ask": quote[1], "bid_size": quote[2], "ask_size": quote[3],
        "bid_mean": statistics[0], "bid_std": statistics[1], "ask_mean": statistics[2], "ask_std": statistics[3],
        "n_obs": statistics[4], "bid_z": bid_z, "ask_z": ask_z,
        "rule_alert": bool(rule_codes), "max_abs_z": max(abs(bid_z), abs(ask_z)), "reason_codes": rule_codes,
        "rules_version": "cat.sch.etf_rules_model/2", "scoring_mode": "endpoint",
        "model_alert": model is not None, "anomaly_score": model["score"] if model else 0.41,
        "anomaly_threshold": 0.62,
        "shap_feature_names": names if model else None,
        "shap_values": model["shap"] if model else None,
        "shap_reason_codes": model["codes"] if model else None,
        "model_version": "cat.sch.etf_anomaly_model/2", "model_unavailable": False,
    }
    row.update({name: features.get(name, 0.0) for name in FEATURE_COLUMNS if name not in row})
    return row


def narrative_events() -> list[dict]:
    """Alert events as the scoring flow stores them: an escalation, a model-only alert, and a
    quote that both detectors flag. The narrative contract fixture is built from these."""
    from etf_etl.alerts import decide
    from etf_etl.config import load_config

    alerting = load_config(str(CONFIG_PATH), "dev").alerting
    calm = _scored_quote(
        "q-100", 100.0, "ETF011", "BATS", (55.21, 55.24, 300.0, 400.0), (55.15, 0.025, 55.18, 0.025, 980),
        2.4, 2.4, ["bid 55.2100 is 2.4σ above rolling mean 55.1500 (σ 0.0250, n 980)"], None, {"spread_ratio": 1.0},
    )
    first = decide(pd.DataFrame([calm]), [], alerting, 1)
    rows = [
        _scored_quote(
            "q-130", 130.0, "ETF011", "BATS", (55.265, 55.295, 300.0, 400.0), (55.15, 0.025, 55.18, 0.025, 1020),
            4.6, 4.6, [
                "bid 55.2650 is 4.6σ above rolling mean 55.1500 (σ 0.0250, n 1020)",
                "ask 55.2950 is 4.6σ above rolling mean 55.1800 (σ 0.0250, n 1020)",
            ], None, {"spread_ratio": 1.0, "ret_z": 3.9},
        ),
        _scored_quote(
            "q-279", 279.795, "ETF020", "XNAS", (73.09, 73.12, 900.0, 1100.0), (73.1, 0.0083, 73.105, 0.0094, 1513),
            -1.2, 1.6, [], {
                "score": 0.81, "shap": [0.22, 0.31, 4.09, -0.05, -0.02],
                "codes": ["spread_ratio=6.2 (+4.09)", "ask_z=1.6 (+0.31)", "bid_z=-1.2 (+0.22)"],
            }, {"spread_bps": 4.1, "spread_ratio": 6.2, "mid_ret_bps": 0.2, "ret_z": 0.3, "venue_dispersion_bps": 0.4},
        ),
        _scored_quote(
            "q-281", 281.12, "ETF007", "ARCX", (101.0, 101.05, 500.0, 700.0), (100.0, 0.2, 100.05, 0.2, 2210),
            5.0, 5.0, [
                "bid 101.0000 is 5.0σ above rolling mean 100.0000 (σ 0.2000, n 2210)",
                "ask 101.0500 is 5.0σ above rolling mean 100.0500 (σ 0.2000, n 2210)",
            ], {
                "score": 0.74, "shap": [1.9, 1.7, -0.2, 2.2, 3.1],
                "codes": ["venue_dispersion_bps=80 (+3.10)", "ret_z=9.1 (+2.20)", "bid_z=5 (+1.90)"],
            }, {"spread_bps": 4.9, "spread_ratio": 1.0, "mid_ret_bps": 99.0, "ret_z": 9.1, "venue_dispersion_bps": 80.0},
        ),
    ]
    return decide(pd.DataFrame(rows), first.states, alerting, 2).events


if __name__ == "__main__":
    # Regenerate the narrative request fixture after a deliberate change to the alert payload:
    #   uv run python tests/helpers.py
    # then copy it to narrative-generation/tests/fixtures/ so that both sides test the same payloads.
    from etf_etl.narratives import to_request
    from etf_etl.serving_client import to_payload

    request = json.loads(to_payload(to_request(narrative_events())))
    (FIXTURES / "narrative_request.json").write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {FIXTURES / 'narrative_request.json'}")
