import numpy as np
import pandas as pd
import pytest

from etf_rule_alerts.rules import INPUT_COLUMNS, OUTPUT_COLUMNS, evaluate_price_band


def quote(**overrides) -> dict:
    row = {
        "event_id": "q-1", "etf_id": "ETF001", "venue": "XNAS",
        "bid": 100.0, "ask": 100.02,
        "bid_mean": 100.0, "bid_std": 0.05, "ask_mean": 100.02, "ask_std": 0.05,
        "n_obs": 500,
    }
    row.update(overrides)
    return row


def run(rows, threshold=2.0, sides=("bid", "ask")) -> pd.DataFrame:
    return evaluate_price_band(pd.DataFrame(rows), threshold, sides)


def test_quote_inside_band_does_not_alert():
    result = run([quote()])
    assert list(result.columns) == OUTPUT_COLUMNS
    assert not result.loc[0, "alert"]
    assert result.loc[0, "breaches"] == []
    assert result.loc[0, "reason_codes"] == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"bid": 100.15}, ["BID_ABOVE"]),
        ({"bid": 99.85}, ["BID_BELOW"]),
        ({"ask": 100.17}, ["ASK_ABOVE"]),
        ({"ask": 99.87}, ["ASK_BELOW"]),
        ({"bid": 99.85, "ask": 100.17}, ["BID_BELOW", "ASK_ABOVE"]),
    ],
)
def test_each_side_and_direction(overrides, expected):
    result = run([quote(**overrides)])
    assert result.loc[0, "alert"]
    assert result.loc[0, "breaches"] == expected
    assert len(result.loc[0, "reason_codes"]) == len(expected)


def test_boundary_is_inclusive():
    # Statistics chosen so the z-score is exactly 2.0 in floating point.
    at = run([quote(bid=102.0, bid_mean=100.0, bid_std=1.0)])
    below = run([quote(bid=101.99, bid_mean=100.0, bid_std=1.0)])
    assert at.loc[0, "bid_z"] == 2.0 and at.loc[0, "alert"]
    assert not below.loc[0, "alert"]


def test_threshold_is_configurable():
    row = quote(bid=100.12)  # 2.4 sigma
    assert run([row], threshold=2.0).loc[0, "alert"]
    assert not run([row], threshold=3.0).loc[0, "alert"]


def test_sides_restrict_which_prices_are_checked():
    row = quote(ask=100.5)
    assert run([row], sides=("bid", "ask")).loc[0, "alert"]
    result = run([row], sides=("bid",))
    assert not result.loc[0, "alert"]
    assert result.loc[0, "max_abs_z"] == 0.0
    # The z-score is still reported for the unchecked side.
    assert result.loc[0, "ask_z"] > 2


@pytest.mark.parametrize("std", [0.0, -1.0, np.nan])
def test_degenerate_statistics_never_alert(std):
    result = run([quote(bid=150.0, bid_std=std)])
    assert not result.loc[0, "alert"]
    assert result.loc[0, "bid_z"] == 0.0


def test_reason_code_names_the_breach():
    result = run([quote(bid=100.135)])
    reason = result.loc[0, "reason_codes"][0]
    assert reason.startswith("bid 100.1350 is 2.7σ above rolling mean 100.0000")
    assert "n 500" in reason


def test_rows_are_returned_in_input_order():
    rows = [quote(event_id=f"q-{i}", bid=100.0 + (0.2 if i % 2 else 0.0)) for i in range(6)]
    result = run(rows)
    assert list(result["event_id"]) == [f"q-{i}" for i in range(6)]
    assert list(result["alert"]) == [False, True] * 3
    assert result["max_abs_z"].tolist() == pytest.approx([0.0, 4.0] * 3)


def test_missing_input_column_is_an_error():
    frame = pd.DataFrame([quote()]).drop(columns=["bid_std"])
    with pytest.raises(ValueError, match="bid_std"):
        evaluate_price_band(frame, 2.0)


def test_extra_columns_are_ignored():
    frame = pd.DataFrame([quote(bid=100.2)])
    frame["spread_bps"] = 2.0
    assert set(INPUT_COLUMNS) < set(frame.columns)
    assert evaluate_price_band(frame, 2.0).loc[0, "alert"]
