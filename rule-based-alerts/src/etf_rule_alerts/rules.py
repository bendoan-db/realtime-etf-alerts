"""The price-band rule.

A quote alerts when its bid or ask is at least `sigma_threshold` rolling standard
deviations away from its rolling mean. The rolling statistics are supplied by the
caller; this function only applies the comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

INPUT_COLUMNS = [
    "event_id", "etf_id", "venue",
    "bid", "ask",
    "bid_mean", "bid_std", "ask_mean", "ask_std",
    "n_obs",
]
OUTPUT_COLUMNS = ["event_id", "alert", "bid_z", "ask_z", "breaches", "max_abs_z", "reason_codes"]


def _z_score(value: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(value - mean) / std, or 0 where the statistics are missing or degenerate."""
    usable = np.isfinite(value) & np.isfinite(mean) & np.isfinite(std) & (std > 0)
    z = np.zeros(len(value), dtype="float64")
    np.divide(value - mean, std, out=z, where=usable)
    return z


def evaluate_price_band(
    quotes: pd.DataFrame,
    sigma_threshold: float,
    sides: list[str] | tuple[str, ...] = ("bid", "ask"),
) -> pd.DataFrame:
    """Apply the price-band rule to a frame of quotes.

    `quotes` must contain INPUT_COLUMNS. Returns one row per input row, in the
    same order, with OUTPUT_COLUMNS.
    """
    missing = [c for c in INPUT_COLUMNS if c not in quotes.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")

    n = len(quotes)
    z = {
        side: _z_score(
            quotes[side].to_numpy("float64"),
            quotes[f"{side}_mean"].to_numpy("float64"),
            quotes[f"{side}_std"].to_numpy("float64"),
        )
        for side in ("bid", "ask")
    }

    breaches: list[list[str]] = [[] for _ in range(n)]
    reasons: list[list[str]] = [[] for _ in range(n)]
    max_abs_z = np.zeros(n, dtype="float64")
    n_obs = quotes["n_obs"].to_numpy()

    for side in sides:
        abs_z = np.abs(z[side])
        max_abs_z = np.maximum(max_abs_z, abs_z)
        values = quotes[side].to_numpy("float64")
        means = quotes[f"{side}_mean"].to_numpy("float64")
        stds = quotes[f"{side}_std"].to_numpy("float64")
        for i in np.flatnonzero(abs_z >= sigma_threshold):
            direction = "above" if z[side][i] > 0 else "below"
            breaches[i].append(f"{side.upper()}_{direction.upper()}")
            reasons[i].append(
                f"{side} {values[i]:.4f} is {abs_z[i]:.1f}σ {direction} rolling mean "
                f"{means[i]:.4f} (σ {stds[i]:.4f}, n {int(n_obs[i])})"
            )

    return pd.DataFrame({
        "event_id": quotes["event_id"].to_numpy(),
        "alert": [len(b) > 0 for b in breaches],
        "bid_z": z["bid"],
        "ask_z": z["ask"],
        "breaches": breaches,
        "max_abs_z": max_abs_z,
        "reason_codes": reasons,
    })
