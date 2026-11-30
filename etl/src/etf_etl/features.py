"""Rolling statistics and features.

One implementation, used by the scoring handler (micro-batch by micro-batch,
with state loaded from Lakebase) and by the feature-table job (replaying history
from an empty state). Features for a quote are computed against the state
*before* that quote, and quotes are processed strictly in the order given, so
the result does not depend on how a stream is cut into batches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from etf_etl.config import FeaturesConfig

# Rolling statistics sent to the rules endpoint alongside the quote.
STAT_COLUMNS = ["bid_mean", "bid_std", "ask_mean", "ask_std", "n_obs"]

# Features published in the feature table and sent to the anomaly endpoint.
FEATURE_COLUMNS = [
    "bid_z", "ask_z", "spread_bps", "spread_ratio", "mid_ret_bps", "ret_z",
    "venue_dispersion_bps", "quote_gap_s", "size_imbalance",
]

# Everything the pipeline posts to an endpoint. Each model reads the columns its
# signature declares and ignores the rest.
SCORING_COLUMNS = ["event_id", "etf_id", "venue", "bid", "ask", *STAT_COLUMNS, *FEATURE_COLUMNS]

QUOTE_COLUMNS = ["event_id", "etf_id", "venue", "bid", "ask", "bid_size", "ask_size", "event_time"]


@dataclass(slots=True)
class KeyState:
    """Rolling state for one ETF x venue."""
    n_obs: int = 0
    bid_mean: float = 0.0
    bid_var: float = 0.0
    ask_mean: float = 0.0
    ask_var: float = 0.0
    spread_mean_bps: float = 0.0
    ret_var: float = 0.0
    last_bid: float = 0.0
    last_ask: float = 0.0
    last_event_ts: float = 0.0      # epoch seconds


@dataclass
class FeatureResult:
    frame: pd.DataFrame                              # one row per input quote, same order
    touched: set[tuple[str, str]] = field(default_factory=set)   # keys whose state changed


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _epoch_seconds(event_time: pd.Series) -> list[float]:
    if pd.api.types.is_numeric_dtype(event_time):
        return event_time.astype("float64").tolist()
    stamps = pd.to_datetime(event_time, utc=True)
    return (stamps.astype("int64") / _ticks_per_second(stamps)).tolist()


def _ticks_per_second(stamps: pd.Series) -> float:
    unit = getattr(stamps.dt, "unit", "ns")
    return {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[unit]


def compute_features(
    quotes: pd.DataFrame,
    state: dict[tuple[str, str], KeyState],
    params: FeaturesConfig,
) -> FeatureResult:
    """Compute features for `quotes` in order, updating `state` in place.

    `quotes` needs QUOTE_COLUMNS. `state` maps (etf_id, venue) to KeyState and
    should contain every venue of the ETFs in the batch, so that cross-venue
    dispersion can see the other venues' latest quotes.
    """
    n = len(quotes)
    alpha = 2.0 / (params.ewma_span + 1.0)
    floor_fraction = params.min_std_bps * 1e-4
    clip = params.clip_updates_at_sigma
    min_obs = params.min_observations

    etfs = quotes["etf_id"].tolist()
    venues = quotes["venue"].tolist()
    bids = quotes["bid"].astype("float64").tolist()
    asks = quotes["ask"].astype("float64").tolist()
    bid_sizes = quotes["bid_size"].astype("float64").tolist()
    ask_sizes = quotes["ask_size"].astype("float64").tolist()
    times = _epoch_seconds(quotes["event_time"])

    # Latest mid per venue, per ETF, for cross-venue dispersion.
    latest_mid: dict[str, dict[str, float]] = {}
    for (etf, venue), s in state.items():
        if s.n_obs > 0:
            latest_mid.setdefault(etf, {})[venue] = (s.last_bid + s.last_ask) / 2.0

    out = {name: np.zeros(n) for name in ("bid_mean", "bid_std", "ask_mean", "ask_std", *FEATURE_COLUMNS)}
    n_obs_out = np.zeros(n, dtype="int64")
    warm_out = np.zeros(n, dtype=bool)
    touched: set[tuple[str, str]] = set()

    for i in range(n):
        etf, venue, bid, ask, t = etfs[i], venues[i], bids[i], asks[i], times[i]
        key = (etf, venue)
        s = state.get(key)
        if s is None:
            s = state[key] = KeyState()

        mid = (bid + ask) / 2.0
        spread_bps = (ask - bid) / mid * 1e4
        seen = s.n_obs > 0
        warm = s.n_obs >= min_obs

        # ---- features against the state before this quote ------------------
        if seen:
            bid_mean, ask_mean = s.bid_mean, s.ask_mean
            bid_std = max(math.sqrt(s.bid_var), bid_mean * floor_fraction)
            ask_std = max(math.sqrt(s.ask_var), ask_mean * floor_fraction)
            last_mid = (s.last_bid + s.last_ask) / 2.0
            mid_ret_bps = (mid - last_mid) / last_mid * 1e4
            ret_std = max(math.sqrt(s.ret_var), params.min_std_bps)
            out["bid_z"][i] = (bid - bid_mean) / bid_std
            out["ask_z"][i] = (ask - ask_mean) / ask_std
            out["spread_ratio"][i] = spread_bps / s.spread_mean_bps if s.spread_mean_bps > 0 else 1.0
            out["mid_ret_bps"][i] = mid_ret_bps
            out["ret_z"][i] = mid_ret_bps / ret_std
            out["quote_gap_s"][i] = max(t - s.last_event_ts, 0.0)
        else:
            bid_mean, ask_mean = bid, ask
            bid_std, ask_std = bid * floor_fraction, ask * floor_fraction
            mid_ret_bps, ret_std = 0.0, params.min_std_bps
            out["spread_ratio"][i] = 1.0

        others = [m for v, m in latest_mid.get(etf, {}).items() if v != venue]
        if others:
            others.sort()
            half = len(others) // 2
            median = others[half] if len(others) % 2 else (others[half - 1] + others[half]) / 2.0
            out["venue_dispersion_bps"][i] = (mid - median) / median * 1e4

        total_size = bid_sizes[i] + ask_sizes[i]
        if total_size > 0:          # false for NaN sizes as well
            out["size_imbalance"][i] = (bid_sizes[i] - ask_sizes[i]) / total_size

        out["bid_mean"][i], out["bid_std"][i] = bid_mean, bid_std
        out["ask_mean"][i], out["ask_std"][i] = ask_mean, ask_std
        out["spread_bps"][i] = spread_bps
        n_obs_out[i] = s.n_obs
        warm_out[i] = warm

        # ---- update the state ----------------------------------------------
        if seen:
            d_bid, d_ask, ret = bid - bid_mean, ask - ask_mean, mid_ret_bps
            if clip is not None and warm:
                # A spike should not widen its own band.
                d_bid = _clamp(d_bid, clip * bid_std)
                d_ask = _clamp(d_ask, clip * ask_std)
                ret = _clamp(ret, clip * ret_std)
            # Warm start: until the window has filled, weight every quote equally
            # (a plain running mean and variance), then switch to exponential
            # weighting. Starting with the small steady-state weight would leave
            # the statistics anchored to the first quote for a long time.
            rate = max(alpha, 1.0 / (s.n_obs + 1))
            ret_rate = max(alpha, 1.0 / s.n_obs)
            s.bid_mean = bid_mean + rate * d_bid
            s.bid_var = (1.0 - rate) * (s.bid_var + rate * d_bid * d_bid)
            s.ask_mean = ask_mean + rate * d_ask
            s.ask_var = (1.0 - rate) * (s.ask_var + rate * d_ask * d_ask)
            s.spread_mean_bps += rate * (spread_bps - s.spread_mean_bps)
            s.ret_var = (1.0 - ret_rate) * s.ret_var + ret_rate * ret * ret
        else:
            s.bid_mean, s.ask_mean, s.spread_mean_bps = bid, ask, spread_bps
        s.n_obs += 1
        s.last_bid, s.last_ask, s.last_event_ts = bid, ask, t
        latest_mid.setdefault(etf, {})[venue] = mid
        touched.add(key)

    frame = pd.DataFrame({"event_id": quotes["event_id"].to_numpy(), **out})
    frame["n_obs"] = n_obs_out
    frame["warm"] = warm_out
    return FeatureResult(frame=frame[["event_id", *STAT_COLUMNS, *FEATURE_COLUMNS, "warm"]], touched=touched)


def replay(quotes: pd.DataFrame, params: FeaturesConfig) -> pd.DataFrame:
    """Features for a history of quotes, starting from an empty state.

    `quotes` must already be in processing order and contain every venue of the
    ETFs it covers. Returns the input columns plus statistics and features.
    """
    result = compute_features(quotes, {}, params)
    features = result.frame.drop(columns=["event_id"]).reset_index(drop=True)
    return pd.concat([quotes.reset_index(drop=True), features], axis=1)
