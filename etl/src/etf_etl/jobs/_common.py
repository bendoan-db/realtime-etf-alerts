"""Shared plumbing for job entry points."""

from __future__ import annotations

import argparse

from etf_etl.config import Config, load_config


def parse_args(description: str, extra=None) -> tuple[Config, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="path to config.yaml")
    parser.add_argument("--env", required=True, help="environment name (bundle target)")
    if extra:
        extra(parser)
    args = parser.parse_args()
    return load_config(args.config, args.env), args


def get_spark():
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    return spark


def table_exists(spark, full_name: str) -> bool:
    return spark.catalog.tableExists(full_name)


GROUND_TRUTH_TABLE = "sim_injected_anomalies"


def write_ground_truth(spark, cfg: Config, start_epoch_s: float, end_epoch_s: float) -> int:
    """Replace the simulator's ground truth for anomalies starting in [start, end)."""
    from etf_etl import simulator

    table = cfg.qualified(GROUND_TRUTH_TABLE)
    spark.sql(
        f"""CREATE TABLE IF NOT EXISTS {table} (
                anomaly_id STRING, kind STRING, etf_id STRING, venue STRING,
                start_time TIMESTAMP, end_time TIMESTAMP, magnitude DOUBLE)"""
    )
    import pandas as pd

    schedule = simulator.anomaly_schedule(cfg.simulator, start_epoch_s, end_epoch_s)
    first = pd.Timestamp(start_epoch_s, unit="s", tz="UTC")
    last = pd.Timestamp(end_epoch_s, unit="s", tz="UTC")
    schedule = schedule[(schedule["start_time"] >= first) & (schedule["start_time"] < last)]
    spark.sql(
        f"""DELETE FROM {table}
            WHERE start_time >= timestamp_micros({int(start_epoch_s * 1e6)})
              AND start_time < timestamp_micros({int(end_epoch_s * 1e6)})"""
    )
    if len(schedule):
        spark.createDataFrame(schedule).write.mode("append").saveAsTable(table)
    return len(schedule)
