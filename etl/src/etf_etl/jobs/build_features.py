"""etl_build_features: publish the feature table that ml-alerts trains on.

Replays quotes through the pipeline's own feature functions, per ETF, in the
order the stream uses. Input is `silver_etf_quotes`; when the source is the
simulator and silver does not yet cover the window, the gap is filled with
history from the same generator (which is also what makes a first training run
possible before the pipeline has collected any data).
"""

from __future__ import annotations

import time

from etf_etl import schema, simulator
from etf_etl.config import FeaturesConfig
from etf_etl.features import FEATURE_COLUMNS, QUOTE_COLUMNS, STAT_COLUMNS, replay
from etf_etl.jobs._common import get_spark, parse_args, table_exists, write_ground_truth

HISTORY_TABLE = "sim_etf_quotes_history"
SILVER_TABLE = "silver_etf_quotes"

_QUOTE_SELECT = [
    "event_id", "etf_id", "venue", "bid", "ask", "bid_size", "ask_size",
    "unix_micros(event_time) AS event_time_us", "unix_micros(source_ts) AS source_ts_us",
    "source_partition", "source_offset",
]
_REPLAY_SCHEMA = (
    "event_id string, etf_id string, venue string, bid double, ask double, bid_size double, ask_size double, "
    "event_time_us long, source_ts_us long, bid_mean double, bid_std double, ask_mean double, ask_std double, "
    "n_obs long, " + ", ".join(f"{name} double" for name in FEATURE_COLUMNS) + ", warm boolean"
)
_REPLAY_COLUMNS = [field.split()[0] for field in _REPLAY_SCHEMA.split(", ")]


def _replay_udf(params_json: str):
    def replay_etf(quotes):
        params = FeaturesConfig.model_validate_json(params_json)
        quotes = quotes.sort_values(
            ["source_ts_us", "source_partition", "source_offset"], kind="stable", ignore_index=True
        )
        quotes["event_time"] = quotes["event_time_us"] / 1e6
        extra = [c for c in quotes.columns if c not in QUOTE_COLUMNS]
        return replay(quotes[[*QUOTE_COLUMNS, *extra]], params)[_REPLAY_COLUMNS]
    return replay_etf


def main() -> None:
    cfg, _ = parse_args(__doc__)
    spark = get_spark()
    table = cfg.feature_table
    now = time.time()
    window_start = now - table.lookback_hours * 3600
    read_start = window_start - table.warmup_minutes * 60
    since = f"event_time >= timestamp_micros({int(read_start * 1e6)})"

    quotes, silver_min = None, None
    silver = cfg.qualified(SILVER_TABLE)
    if table_exists(spark, silver):
        quotes = spark.table(silver).where(since).selectExpr(*_QUOTE_SELECT)
        silver_min = quotes.selectExpr("min(event_time_us) AS m").first()["m"]
        print(f"{silver}: earliest quote in window at epoch {silver_min}")

    if cfg.source.type == "simulator":
        history = cfg.qualified(HISTORY_TABLE)
        history_start = max(read_start, now - cfg.simulator.bootstrap_hours * 3600)
        history_end = silver_min / 1e6 if silver_min else now
        if history_end - history_start > 60:
            raw = simulator.historical_quotes(spark, cfg.simulator, history_start, history_end)
            (
                schema.parse_quotes(raw, cfg.source.field_mapping)
                .where(schema.valid_condition())
                .drop("raw_value")
                .dropDuplicates(["event_id"])
                .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(history)
            )
            print(f"{history}: generated {(history_end - history_start) / 3600:.2f} hours of simulated quotes")
        if table_exists(spark, history):
            simulated = spark.table(history).where(since).selectExpr(*_QUOTE_SELECT)
            quotes = simulated if quotes is None else quotes.unionByName(simulated).dropDuplicates(["event_id"])
        n_anomalies = write_ground_truth(spark, cfg, history_start, now)
        print(f"ground truth: {n_anomalies} injected anomalies recorded")

    if quotes is None:
        raise SystemExit(f"no quotes to build features from: {silver} does not exist yet")

    features = quotes.groupBy("etf_id").applyInPandas(
        _replay_udf(cfg.features.model_dump_json()), schema=_REPLAY_SCHEMA
    )
    target = cfg.qualified(table.name)
    (
        features.where(f"warm AND event_time_us >= {int(window_start * 1e6)}")
        .selectExpr(
            "event_id", "etf_id", "venue",
            "timestamp_micros(event_time_us) AS event_time", "timestamp_micros(source_ts_us) AS source_ts",
            "bid", "ask", "bid_size", "ask_size", *STAT_COLUMNS, *FEATURE_COLUMNS,
        )
        .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)
    )
    summary = spark.table(target).selectExpr(
        "count(*) AS n", "count(DISTINCT etf_id) AS etfs", "min(event_time) AS first", "max(event_time) AS last"
    ).first()
    print(f"{target}: {summary['n']:,} rows, {summary['etfs']} ETFs, {summary['first']} to {summary['last']}")


if __name__ == "__main__":
    main()
