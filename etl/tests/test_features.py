import math

import numpy as np
import pandas as pd
import pytest

from etf_etl.config import FeaturesConfig
from etf_etl.features import FEATURE_COLUMNS, STAT_COLUMNS, KeyState, compute_features, replay
from helpers import START_TICK, simulated_batch

PARAMS = FeaturesConfig(ewma_span=50, min_observations=10, min_std_bps=0.5, clip_updates_at_sigma=None)


def quotes_for(bids, etf="ETF001", venue="XNAS", spread=0.02, start=1_000.0, step=1.0) -> pd.DataFrame:
    bids = np.asarray(bids, dtype="float64")
    return pd.DataFrame({
        "event_id": [f"{venue}-{i}" for i in range(len(bids))],
        "etf_id": etf, "venue": venue,
        "bid": bids, "ask": bids + spread,
        "bid_size": 500.0, "ask_size": 300.0,
        "event_time": start + step * np.arange(len(bids)),
    })


def test_statistics_match_a_reference_implementation():
    rng = np.random.default_rng(7)
    bids = 100 + np.cumsum(rng.normal(0, 0.01, 400))
    result = compute_features(quotes_for(bids), {}, PARAMS).frame

    alpha = 2 / (PARAMS.ewma_span + 1)
    mean, var = bids[0], 0.0
    for i in range(1, len(bids)):
        std = max(math.sqrt(var), mean * PARAMS.min_std_bps * 1e-4)
        assert result.loc[i, "bid_mean"] == pytest.approx(mean, rel=1e-12)
        assert result.loc[i, "bid_std"] == pytest.approx(std, rel=1e-12)
        assert result.loc[i, "bid_z"] == pytest.approx((bids[i] - mean) / std, rel=1e-9)
        rate = max(alpha, 1 / (i + 1))                    # i quotes seen so far; this is quote i + 1
        delta = bids[i] - mean
        mean += rate * delta
        var = (1 - rate) * (var + rate * delta * delta)


def test_warm_start_equals_a_plain_running_mean_and_variance():
    rng = np.random.default_rng(5)
    bids = 100 + rng.normal(0, 0.05, 40)                  # far fewer quotes than the span
    params = PARAMS.model_copy(update={"ewma_span": 500})
    result = compute_features(quotes_for(bids), {}, params).frame
    for i in (5, 20, 39):
        assert result.loc[i, "bid_mean"] == pytest.approx(bids[:i].mean(), rel=1e-12)
        assert result.loc[i, "bid_std"] == pytest.approx(bids[:i].std(), rel=1e-9)


def test_rolling_std_estimates_the_true_std_soon_after_warm_up():
    """Without the warm start the estimate would be badly off this early."""
    rng = np.random.default_rng(11)
    params = PARAMS.model_copy(update={"ewma_span": 500, "min_observations": 100})
    estimates = []
    for _ in range(40):
        bids = 100 + rng.normal(0, 0.05, 130)
        estimates.append(compute_features(quotes_for(bids), {}, params).frame.loc[120, "bid_std"])
    assert np.mean(estimates) == pytest.approx(0.05, rel=0.1)


def test_result_does_not_depend_on_batch_boundaries(cfg):
    batch = simulated_batch(cfg.simulator, START_TICK, 600)
    batch["event_time"] = batch["event_time_us"] / 1e6
    whole_state: dict = {}
    whole = compute_features(batch, whole_state, cfg.features).frame

    split_state: dict = {}
    pieces = [
        compute_features(batch.iloc[i:i + 173].reset_index(drop=True), split_state, cfg.features).frame
        for i in range(0, len(batch), 173)
    ]
    pd.testing.assert_frame_equal(pd.concat(pieces, ignore_index=True), whole)
    assert split_state == whole_state


def test_keys_are_scored_only_after_warm_up():
    frame = compute_features(quotes_for(np.full(25, 100.0)), {}, PARAMS).frame
    assert list(frame["warm"]) == [False] * 10 + [True] * 15
    assert list(frame["n_obs"]) == list(range(25))


def test_sigma_floor_prevents_division_by_zero():
    frame = compute_features(quotes_for(np.full(30, 200.0)), {}, PARAMS).frame
    assert (frame["bid_z"] == 0).all()
    assert frame.loc[29, "bid_std"] == pytest.approx(200.0 * 0.5e-4)
    jump = compute_features(quotes_for([*np.full(30, 200.0), 200.02]), {}, PARAMS).frame
    assert jump.loc[30, "bid_z"] == pytest.approx(0.02 / (200.0 * 0.5e-4))


def test_clipping_stops_a_spike_from_widening_its_own_band():
    rng = np.random.default_rng(3)
    bids = 100 + rng.normal(0, 0.01, 300)
    bids[200:205] += 1.0                                  # a 100-sigma spike
    unclipped = compute_features(quotes_for(bids), {}, PARAMS).frame
    clipped = compute_features(
        quotes_for(bids), {}, PARAMS.model_copy(update={"clip_updates_at_sigma": 4.0})
    ).frame
    assert unclipped.loc[210, "bid_std"] > 10 * clipped.loc[210, "bid_std"]
    assert abs(clipped.loc[204, "bid_z"]) > 30            # the spike is still fully visible
    assert clipped.loc[210, "bid_std"] < 0.03


def test_cross_venue_dispersion_uses_the_other_venues_latest_mids():
    quotes = pd.concat([
        quotes_for([100.00], venue="XNAS", start=1.0),
        quotes_for([100.02], venue="ARCX", start=2.0),
        quotes_for([100.52], venue="BATS", start=3.0),
    ], ignore_index=True)
    frame = compute_features(quotes, {}, PARAMS).frame
    assert frame.loc[0, "venue_dispersion_bps"] == 0                       # nothing to compare with yet
    assert frame.loc[1, "venue_dispersion_bps"] == pytest.approx(2.0, rel=1e-3)
    median = (100.01 + 100.03) / 2
    assert frame.loc[2, "venue_dispersion_bps"] == pytest.approx((100.53 - median) / median * 1e4)


def test_other_features():
    quotes = quotes_for([100.0, 100.1], step=2.5)
    quotes["bid_size"] = [900.0, float("nan")]
    quotes["ask_size"] = [300.0, 300.0]
    frame = compute_features(quotes, {}, PARAMS).frame
    assert frame.loc[0, "size_imbalance"] == pytest.approx(0.5)
    assert frame.loc[1, "size_imbalance"] == 0                             # missing size
    assert frame.loc[1, "quote_gap_s"] == pytest.approx(2.5)
    assert frame.loc[1, "mid_ret_bps"] == pytest.approx(0.1 / 100.01 * 1e4)
    assert frame.loc[1, "spread_bps"] == pytest.approx(0.02 / 100.11 * 1e4)
    assert frame.loc[1, "spread_ratio"] == pytest.approx(frame.loc[1, "spread_bps"] / frame.loc[0, "spread_bps"])
    assert not frame[[*FEATURE_COLUMNS, *STAT_COLUMNS]].isna().any().any()


def test_state_is_loaded_and_updated_in_place():
    state = {("ETF001", "XNAS"): KeyState(
        n_obs=500, bid_mean=100.0, bid_var=0.0004, ask_mean=100.02, ask_var=0.0004,
        spread_mean_bps=2.0, ret_var=1.0, last_bid=100.0, last_ask=100.02, last_event_ts=999.0,
    )}
    result = compute_features(quotes_for([100.06]), state, PARAMS)
    assert result.frame.loc[0, "warm"]
    assert result.frame.loc[0, "bid_z"] == pytest.approx(0.06 / 0.02, rel=1e-3)
    assert result.touched == {("ETF001", "XNAS")}
    assert state[("ETF001", "XNAS")].n_obs == 501
    assert state[("ETF001", "XNAS")].last_bid == 100.06


def test_replay_returns_inputs_with_features(cfg):
    batch = simulated_batch(cfg.simulator, START_TICK, 50)
    batch["event_time"] = batch["event_time_us"] / 1e6
    replayed = replay(batch, cfg.features)
    assert len(replayed) == len(batch)
    assert list(replayed["event_id"]) == list(batch["event_id"])
    assert {"source_offset", *FEATURE_COLUMNS, *STAT_COLUMNS, "warm"} <= set(replayed.columns)
