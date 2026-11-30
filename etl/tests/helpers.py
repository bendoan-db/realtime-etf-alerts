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
