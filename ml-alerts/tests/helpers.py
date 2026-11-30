"""Shared test helpers: a small synthetic feature table with labelled anomalies."""
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
FIXTURES = Path(__file__).parent / "fixtures"
KEYS = [("ETF001", "XNAS"), ("ETF001", "ARCX"), ("ETF002", "XNAS"), ("ETF002", "BATS")]
START = pd.Timestamp("2026-11-12T14:00:00Z")


def synthetic_features(rows_per_key: int = 6000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features that look like the etl feature table, plus the anomaly windows injected into them."""
    rng = np.random.default_rng(seed)
    frames, anomalies = [], []
    for k, (etf, venue) in enumerate(KEYS):
        n = rows_per_key
        z = rng.normal(0, 1, n)
        frame = pd.DataFrame({
            "event_id": [f"{etf}-{venue}-{i}" for i in range(n)],
            "etf_id": etf, "venue": venue,
            "event_time": START + pd.to_timedelta(np.arange(n) * 0.75, unit="s"),
            "bid_z": z + rng.normal(0, 0.1, n), "ask_z": z + rng.normal(0, 0.1, n),
            "spread_bps": rng.uniform(2, 8, n), "spread_ratio": rng.normal(1, 0.05, n),
            "mid_ret_bps": rng.normal(0, 0.6, n), "ret_z": rng.normal(0, 1, n),
            "venue_dispersion_bps": rng.normal(0, 1, n), "quote_gap_s": rng.exponential(0.75, n),
            "size_imbalance": rng.uniform(-0.9, 0.9, n),
        })
        for j, kind in enumerate(("PRICE_SPIKE", "SPREAD_BLOWOUT", "VENUE_DISLOCATION")):
            first = 1000 + 1500 * j + 100 * k
            rows = slice(first, first + 12)
            if kind == "PRICE_SPIKE":
                frame.loc[frame.index[rows], ["bid_z", "ask_z"]] += 25.0
                frame.loc[frame.index[rows], "venue_dispersion_bps"] += 55.0
            elif kind == "SPREAD_BLOWOUT":
                frame.loc[frame.index[rows], "spread_ratio"] *= 6.0
                frame.loc[frame.index[rows], "spread_bps"] *= 6.0
                frame.loc[frame.index[rows], "bid_z"] -= 4.0
                frame.loc[frame.index[rows], "ask_z"] += 4.0
            else:
                frame.loc[frame.index[rows], ["bid_z", "ask_z"]] += 4.5
                frame.loc[frame.index[rows], "venue_dispersion_bps"] += 22.0
            anomalies.append({
                "kind": kind, "etf_id": etf, "venue": venue,
                "start_time": frame["event_time"].iloc[first],
                "end_time": frame["event_time"].iloc[first + 12],
            })
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(anomalies)
