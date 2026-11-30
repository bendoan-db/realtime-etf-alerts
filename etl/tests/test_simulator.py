import json

import numpy as np
import pandas as pd

from etf_etl import simulator
from helpers import START_TICK, ticks_frame


def quiet(sim):
    """The same simulator without anomalies or malformed records."""
    anomalies = sim.anomalies.model_copy(update={"probability": 0.0})
    return sim.model_copy(update={"anomalies": anomalies, "malformed_rate": 0.0})


def test_output_is_deterministic(cfg):
    ticks = ticks_frame(START_TICK, 50)
    first = simulator.generate_quotes(ticks, cfg.simulator)
    second = simulator.generate_quotes(ticks, cfg.simulator)
    pd.testing.assert_frame_equal(first, second)


def test_events_do_not_depend_on_how_ticks_are_grouped(cfg):
    """Two readers that cut time differently still see the same events."""
    whole = simulator.generate_quotes(ticks_frame(START_TICK, 60), cfg.simulator)
    parts = pd.concat(
        [simulator.generate_quotes(ticks_frame(START_TICK + i, 7), cfg.simulator) for i in range(0, 60, 7)],
        ignore_index=True,
    )
    parts = parts[parts["source_offset"].isin(whole["source_offset"])].reset_index(drop=True)
    assert list(parts["raw_value"]) == list(whole["raw_value"])


def test_rate_and_offsets(cfg):
    raw = simulator.generate_quotes(ticks_frame(START_TICK, 100), cfg.simulator)     # 10 seconds
    assert len(raw) == cfg.simulator.events_per_second * 10
    assert raw["source_offset"].is_monotonic_increasing and raw["source_offset"].is_unique
    assert set(raw["source_partition"]) <= set(range(simulator.SIM_PARTITIONS))


def test_events_belong_to_the_tick_that_just_ended(cfg):
    raw = simulator.generate_quotes(ticks_frame(START_TICK, 5), cfg.simulator)
    available_us = raw["source_ts"].astype("datetime64[us]").astype("int64")
    lag_us = available_us - raw["source_offset"]
    assert (lag_us > 0).all() and (lag_us <= 100_000).all()


def test_quotes_are_well_formed(cfg):
    sim = quiet(cfg.simulator)
    records = [json.loads(v) for v in simulator.generate_quotes(ticks_frame(START_TICK, 100), sim)["raw_value"]]
    assert {r["msg_type"] for r in records} == {"QUOTE"}
    assert all(0 < r["bid"] <= r["ask"] for r in records)
    assert len({r["event_id"] for r in records}) == len(records)
    assert {r["venue"] for r in records} == set(sim.venues)
    assert len({r["etf_id"] for r in records}) == sim.n_etfs
    spreads_bps = [(r["ask"] - r["bid"]) / r["bid"] * 1e4 for r in records]
    assert 1 < np.median(spreads_bps) < 15


def test_malformed_records_are_injected_at_the_configured_rate(cfg):
    sim = cfg.simulator.model_copy(update={"malformed_rate": 0.05})
    values = simulator.generate_quotes(ticks_frame(START_TICK, 300), sim)["raw_value"]
    broken = 0
    for value in values:
        record = json.loads(value)
        if "bid" not in record or record["bid"] <= 0 or record["ask"] < record["bid"] \
                or record["event_time"] == "not-a-timestamp":
            broken += 1
    assert 0.03 < broken / len(values) < 0.07


def test_anomalies_change_prices_only_inside_their_window(cfg):
    sim = cfg.simulator.model_copy(update={"malformed_rate": 0.0})
    start_s = START_TICK / simulator.TICKS_PER_SECOND
    schedule = simulator.anomaly_schedule(sim, start_s, start_s + 3600)
    assert set(schedule["kind"]) == set(sim.anomalies.kinds)
    spike = schedule[schedule["kind"] == "PRICE_SPIKE"].iloc[0]

    first_tick = int(spike["start_time"].timestamp() * simulator.TICKS_PER_SECOND) - 100
    ticks = ticks_frame(first_tick, 400)
    with_anomaly = [json.loads(v) for v in simulator.generate_quotes(ticks, sim)["raw_value"]]
    without = [json.loads(v) for v in simulator.generate_quotes(ticks, quiet(sim))["raw_value"]]

    inside, outside = [], []
    for a, b in zip(with_anomaly, without):
        if a["etf_id"] != spike["etf_id"] or a["venue"] != spike["venue"]:
            continue
        moved_bps = abs(a["bid"] / b["bid"] - 1) * 1e4
        when = pd.Timestamp(a["event_time"])
        (inside if spike["start_time"] <= when < spike["end_time"] else outside).append(moved_bps)
    assert inside and min(inside) > 25                  # magnitude_bps is at least 30
    assert outside and max(outside) < 1e-6


def test_schedule_respects_the_requested_range(cfg):
    start_s = START_TICK / simulator.TICKS_PER_SECOND
    schedule = simulator.anomaly_schedule(cfg.simulator, start_s, start_s + 1800)
    assert (schedule["end_time"] > pd.Timestamp(start_s, unit="s", tz="UTC")).all()
    assert (schedule["start_time"] < pd.Timestamp(start_s + 1800, unit="s", tz="UTC")).all()
    assert schedule["anomaly_id"].is_unique
    durations = (schedule["end_time"] - schedule["start_time"]).dt.total_seconds()
    assert durations.max() <= cfg.simulator.anomalies.slot_seconds
