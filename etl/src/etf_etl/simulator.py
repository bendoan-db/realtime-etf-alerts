"""Deterministic ETF quote simulator.

Every quote is a pure function of (seed, time): there is no state. Time is cut
into 100 ms ticks, and each tick produces the quotes whose event time falls in
the tick that just ended. Because nothing depends on when or where the function
runs, the same code produces:

  * the live stream (ticks come from a Spark `rate` source),
  * historical batches for the first feature build (ticks come from a range), and
  * ground truth for injected anomalies (`anomaly_schedule`).

Two independent readers of the simulated source therefore see identical events,
which is what lets the bronze flow and the scoring flow of the pipeline agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etf_etl.config import SimulatorConfig

TICKS_PER_SECOND = 10
SIM_PARTITIONS = 4
OUTPUT_SCHEMA = "raw_value string, source_partition int, source_offset long, source_ts timestamp"

# Price model. Deviations from each ETF's base price are sums of smooth noise
# at several time scales, in basis points: (period in seconds, amplitude).
_ETF_OCTAVES = ((1800.0, 6.0), (300.0, 4.0), (60.0, 3.0), (12.0, 2.0))
_VENUE_OCTAVE = (20.0, 0.6)          # small venue-specific wobble
_QUOTE_NOISE_BPS = 0.8               # independent noise on every quote
_SPREAD_PERIOD_S = 30.0

# Tags keep the hash streams for different purposes independent.
_T_KEY, _T_BASE, _T_OCTAVE, _T_VENUE, _T_QUOTE, _T_SPREAD, _T_SPREAD_NOISE = 1, 2, 10, 20, 30, 40, 41
_T_SIZE, _T_ANOMALY, _T_MALFORMED = 50, 60, 70

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mix(x: np.ndarray) -> np.ndarray:
    x = (x ^ (x >> np.uint64(30))) * _M1
    x = (x ^ (x >> np.uint64(27))) * _M2
    return x ^ (x >> np.uint64(31))


def _hash(seed: int, tag: int, *parts) -> np.ndarray:
    """64-bit hash of (seed, tag, parts...), vectorized over array parts."""
    with np.errstate(over="ignore"):
        h = _mix(np.array([seed], dtype=np.uint64) + np.array([tag], dtype=np.uint64) * _GOLDEN)
        for part in parts:
            h = _mix(h ^ (np.asarray(part, dtype=np.int64).astype(np.uint64) + _GOLDEN))
    return h


def _uniform(h: np.ndarray) -> np.ndarray:
    """Map a 64-bit hash to a float in [0, 1)."""
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _value_noise(seed: int, tag: int, t: np.ndarray, period: float, *key) -> np.ndarray:
    """Smooth noise in [-1, 1]: random values on a time grid, smoothly interpolated."""
    x = t / period
    i = np.floor(x).astype(np.int64)
    f = x - i
    s = f * f * (3.0 - 2.0 * f)
    a = _uniform(_hash(seed, tag, *key, i)) * 2.0 - 1.0
    b = _uniform(_hash(seed, tag, *key, i + 1)) * 2.0 - 1.0
    return a + (b - a) * s


def _lerp(bounds_by_kind: list[tuple[float, float]], kind_idx: np.ndarray, u: np.ndarray) -> np.ndarray:
    lo = np.array([b[0] for b in bounds_by_kind])[kind_idx]
    hi = np.array([b[1] for b in bounds_by_kind])[kind_idx]
    return lo + (hi - lo) * u


def _anomaly_for_slot(sim: SimulatorConfig, etf_idx, venue_idx, slot) -> dict[str, np.ndarray]:
    """The anomaly, if any, scheduled for each (ETF, venue, slot)."""
    cfg = sim.anomalies
    names = sorted(cfg.kinds)
    kinds = [cfg.kinds[name] for name in names]

    def u(stream: int) -> np.ndarray:
        return _uniform(_hash(sim.seed, _T_ANOMALY + stream, etf_idx, venue_idx, slot))

    weights = np.array([k.weight for k in kinds], dtype=np.float64)
    cumulative = np.cumsum(weights) / weights.sum()
    kind_idx = np.minimum(np.searchsorted(cumulative, u(1), side="right"), len(names) - 1)

    duration = _lerp([k.duration_s for k in kinds], kind_idx, u(2))
    start = np.asarray(slot, dtype=np.float64) * cfg.slot_seconds + u(3) * (cfg.slot_seconds - duration)
    magnitude = _lerp(
        [k.spread_multiple if name == "SPREAD_BLOWOUT" else k.magnitude_bps for name, k in zip(names, kinds)],
        kind_idx, u(4),
    )
    is_spread = np.array([name == "SPREAD_BLOWOUT" for name in names])[kind_idx]
    sign = np.where(is_spread | (u(5) >= 0.5), 1.0, -1.0)
    return {
        "active": u(0) < cfg.probability,
        "kind_idx": kind_idx,
        "is_spread": is_spread,
        "start": start,
        "end": start + duration,
        "magnitude": magnitude * sign,
        "names": np.array(names),
    }


def _events_for_ticks(ticks: np.ndarray, eps: int) -> tuple[np.ndarray, np.ndarray]:
    """Event indices whose event time falls in the 100 ms before each tick."""
    ticks = np.asarray(ticks, dtype=np.int64)
    first = -((-(ticks - 1) * eps) // TICKS_PER_SECOND)      # ceil((tick - 1) * eps / TPS)
    last = -((-ticks * eps) // TICKS_PER_SECOND)             # ceil(tick * eps / TPS), exclusive
    counts = last - first
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    owner = np.repeat(np.arange(len(ticks)), counts)
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    return first[owner] + within, owner


def generate_quotes(ticks: pd.DataFrame, sim: SimulatorConfig) -> pd.DataFrame:
    """Generate the quotes for a set of ticks.

    `ticks` has columns `tick` (100 ms intervals since the epoch) and
    `source_ts` (when the tick's quotes became available). Returns the
    Kafka-shaped frame described by OUTPUT_SCHEMA.
    """
    eps = sim.events_per_second
    n, owner = _events_for_ticks(ticks["tick"].to_numpy(), eps)
    if len(n) == 0:
        return pd.DataFrame({
            "raw_value": pd.Series([], dtype="object"),
            "source_partition": pd.Series([], dtype="int32"),
            "source_offset": pd.Series([], dtype="int64"),
            "source_ts": pd.Series([], dtype=ticks["source_ts"].dtype),
        })

    seed = sim.seed
    n_venues = len(sim.venues)
    event_time_us = n * 1_000_000 // eps
    t = event_time_us / 1e6

    key = (_hash(seed, _T_KEY, n) % np.uint64(sim.n_etfs * n_venues)).astype(np.int64)
    etf_idx, venue_idx = key // n_venues, key % n_venues

    # Mid price: base price times exp(deviation in bps).
    base = 20.0 + 180.0 * _uniform(_hash(seed, _T_BASE, etf_idx))
    deviation = np.zeros(len(n))
    for j, (period, amplitude) in enumerate(_ETF_OCTAVES):
        deviation += amplitude * _value_noise(seed, _T_OCTAVE + j, t, period, etf_idx)
    deviation += _VENUE_OCTAVE[1] * _value_noise(seed, _T_VENUE, t, _VENUE_OCTAVE[0], etf_idx, venue_idx)
    deviation += _QUOTE_NOISE_BPS * (
        _uniform(_hash(seed, _T_QUOTE, n)) + _uniform(_hash(seed, _T_QUOTE + 1, n)) - 1.0
    )
    half_spread = (
        (1.0 + 3.0 * _uniform(_hash(seed, _T_SPREAD, etf_idx)))
        * (1.0 + 0.15 * venue_idx)
        * (1.0 + 0.1 * _value_noise(seed, _T_SPREAD_NOISE, t, _SPREAD_PERIOD_S, etf_idx, venue_idx))
    )

    # Injected anomalies.
    anomaly = _anomaly_for_slot(sim, etf_idx, venue_idx, np.floor(t / sim.anomalies.slot_seconds).astype(np.int64))
    in_window = anomaly["active"] & (t >= anomaly["start"]) & (t < anomaly["end"])
    deviation = np.where(in_window & ~anomaly["is_spread"], deviation + anomaly["magnitude"], deviation)
    half_spread = np.where(in_window & anomaly["is_spread"], half_spread * anomaly["magnitude"], half_spread)

    mid = base * np.exp(deviation * 1e-4)
    bid = np.round(mid * (1.0 - half_spread * 1e-4), 4)
    ask = np.round(mid * (1.0 + half_spread * 1e-4), 4)
    bid_size = 100 * (1 + (_hash(seed, _T_SIZE, n) % np.uint64(20)).astype(np.int64))
    ask_size = 100 * (1 + (_hash(seed, _T_SIZE + 1, n) % np.uint64(20)).astype(np.int64))

    malformed = _uniform(_hash(seed, _T_MALFORMED, n)) < sim.malformed_rate
    malformed_kind = (_hash(seed, _T_MALFORMED + 1, n) % np.uint64(4)).astype(np.int64)

    etf_names = [f"ETF{i + 1:03d}" for i in range(sim.n_etfs)]
    times = np.datetime_as_string(event_time_us.astype("datetime64[us]"), unit="ms")
    values = [
        _to_json(us, etf_names[e], sim.venues[v], b, a, bs, as_, ts, kind if bad else -1)
        for us, e, v, b, a, bs, as_, ts, bad, kind in zip(
            event_time_us.tolist(), etf_idx.tolist(), venue_idx.tolist(), bid.tolist(), ask.tolist(),
            bid_size.tolist(), ask_size.tolist(), times.tolist(), malformed.tolist(), malformed_kind.tolist(),
        )
    ]
    return pd.DataFrame({
        "raw_value": values,
        "source_partition": (etf_idx % SIM_PARTITIONS).astype("int32"),
        "source_offset": event_time_us,
        "source_ts": ticks["source_ts"].to_numpy()[owner],
    })


def _to_json(us, etf, venue, bid, ask, bid_size, ask_size, ts, malformed_kind) -> str:
    """Serialize one quote. `malformed_kind` >= 0 breaks the record on purpose."""
    event_time = f"{ts}Z"
    bid_field = f'"bid":{bid},'
    if malformed_kind == 0:
        bid_field = ""                                   # required field missing
    elif malformed_kind == 1:
        bid_field, ask = f'"bid":{round(ask + 0.05, 4)},', bid   # crossed market
    elif malformed_kind == 2:
        event_time = "not-a-timestamp"
    elif malformed_kind == 3:
        bid_field = f'"bid":{-bid},'                     # negative price
    return (
        f'{{"event_id":"q-{us}","etf_id":"{etf}","venue":"{venue}","msg_type":"QUOTE",'
        f'{bid_field}"ask":{ask},"bid_size":{bid_size},"ask_size":{ask_size},"event_time":"{event_time}"}}'
    )


def anomaly_schedule(sim: SimulatorConfig, start_epoch_s: float, end_epoch_s: float) -> pd.DataFrame:
    """Ground truth: every injected anomaly that overlaps [start, end)."""
    slot_seconds = sim.anomalies.slot_seconds
    slots = np.arange(int(start_epoch_s // slot_seconds), int(end_epoch_s // slot_seconds) + 1, dtype=np.int64)
    etf_idx, venue_idx, slot = (
        a.ravel() for a in np.meshgrid(
            np.arange(sim.n_etfs, dtype=np.int64), np.arange(len(sim.venues), dtype=np.int64), slots, indexing="ij"
        )
    )
    anomaly = _anomaly_for_slot(sim, etf_idx, venue_idx, slot)
    keep = anomaly["active"] & (anomaly["end"] > start_epoch_s) & (anomaly["start"] < end_epoch_s)
    etf_ids = np.array([f"ETF{i + 1:03d}" for i in range(sim.n_etfs)])[etf_idx[keep]]
    venues = np.array(sim.venues)[venue_idx[keep]]
    return pd.DataFrame({
        "anomaly_id": [f"{e}-{v}-{s}" for e, v, s in zip(etf_ids, venues, slot[keep])],
        "kind": anomaly["names"][anomaly["kind_idx"][keep]],
        "etf_id": etf_ids,
        "venue": venues,
        "start_time": pd.to_datetime(anomaly["start"][keep], unit="s", utc=True),
        "end_time": pd.to_datetime(anomaly["end"][keep], unit="s", utc=True),
        "magnitude": anomaly["magnitude"][keep],
    }).sort_values("start_time", ignore_index=True)


# --------------------------------------------------------------------------
# Spark entry points
# --------------------------------------------------------------------------

def _quotes_udf(sim_json: str):
    def generate(batches):
        sim = SimulatorConfig.model_validate_json(sim_json)
        for ticks in batches:
            yield generate_quotes(ticks, sim)
    return generate


def streaming_quotes(spark, sim: SimulatorConfig):
    """Live simulated quotes: one `rate` row per 100 ms tick."""
    ticks = (
        spark.readStream.format("rate").option("rowsPerSecond", TICKS_PER_SECOND).load()
        .selectExpr(f"floor(unix_millis(timestamp) / {1000 // TICKS_PER_SECOND}) AS tick", "timestamp AS source_ts")
    )
    return ticks.mapInPandas(_quotes_udf(sim.model_dump_json()), schema=OUTPUT_SCHEMA)


def historical_quotes(spark, sim: SimulatorConfig, start_epoch_s: float, end_epoch_s: float, partitions: int = 16):
    """Simulated quotes for a past time range, identical to what the stream would have produced."""
    first_tick = int(start_epoch_s * TICKS_PER_SECOND) + 1
    last_tick = int(end_epoch_s * TICKS_PER_SECOND)
    ticks = spark.range(first_tick, last_tick + 1, numPartitions=partitions).selectExpr(
        "id AS tick", f"timestamp_millis(id * {1000 // TICKS_PER_SECOND}) AS source_ts"
    )
    return ticks.mapInPandas(_quotes_udf(sim.model_dump_json()), schema=OUTPUT_SCHEMA)
