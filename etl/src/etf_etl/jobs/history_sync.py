"""etl_history_sync: copy alert events and batch telemetry from Lakebase to Delta.

Each run re-reads a small overlap window and merges on the row keys, so it is
safe to re-run and does not depend on commit order. Rows older than
`lakebase.log_retention_hours` are pruned from Lakebase once they are in Delta.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from etf_etl.jobs._common import get_spark, parse_args
from etf_etl.lakebase import BATCH_LOG_COLUMNS, Lakebase

ALERT_HISTORY_TABLE = "gold_alert_history"
ALERT_CURRENT_VIEW = "gold_alert_current"
BATCH_LOG_TABLE = "pipeline_batch_log"

_ALERT_DDL = (
    "event_id STRING, alert_id STRING, event_type STRING, event_seq INT, etf_id STRING, venue STRING, "
    "alert_type STRING, priority INT, event_time TIMESTAMP, trigger_source_ts TIMESTAMP, batch_id BIGINT, "
    "payload STRING, committed_at TIMESTAMP"
)
_ALERT_SELECT = (
    "event_id, alert_id, event_type, event_seq, etf_id, venue, alert_type, priority, event_time, "
    "trigger_source_ts, batch_id, payload::text AS payload, committed_at"
)


def _batch_log_ddl() -> str:
    def column_type(name: str) -> str:
        if name == "batch_id":
            return "BIGINT"
        if name.startswith("n_"):
            return "INT"
        if name.startswith("ms_"):
            return "DOUBLE"
        if name.endswith("_ts") or name == "committed_at":
            return "TIMESTAMP"
        return "STRING"
    columns = [f"{name} {column_type(name)}" for name in BATCH_LOG_COLUMNS]
    return ", ".join([columns[0], "attempt_at TIMESTAMP", *columns[1:]])


def _sync(spark, lakebase, source, select, target, ddl, keys, time_column, overlap) -> tuple[int, datetime | None]:
    """Merge recent rows of a Lakebase table into a Delta table. Returns (rows read, high-water mark)."""
    spark.sql(f"CREATE TABLE IF NOT EXISTS {target} ({ddl})")
    synced = spark.sql(f"SELECT max({time_column}) AS m FROM {target}").first()["m"]
    names = [field.split()[0] for field in ddl.split(", ")]
    if synced is None:
        rows = lakebase.query(f"SELECT {select} FROM {source}")
    else:
        since = synced.replace(tzinfo=timezone.utc) - overlap
        rows = lakebase.query(f"SELECT {select} FROM {source} WHERE {time_column} >= %s", (since,))
    if rows:
        updates = spark.createDataFrame([tuple(row[name] for name in names) for row in rows], schema=ddl)
        updates.createOrReplaceTempView("sync_updates")
        condition = " AND ".join(f"t.{key} = s.{key}" for key in keys)
        spark.sql(f"MERGE INTO {target} t USING sync_updates s ON {condition} WHEN NOT MATCHED THEN INSERT *")
    synced = spark.sql(f"SELECT max({time_column}) AS m FROM {target}").first()["m"]
    return len(rows), synced.replace(tzinfo=timezone.utc) if synced else None


def main() -> None:
    cfg, _ = parse_args(__doc__)
    spark = get_spark()
    lakebase = Lakebase(cfg.lakebase)
    log = cfg.lakebase.log_schema
    overlap = timedelta(minutes=cfg.history_sync.overlap_minutes)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg.lakebase.log_retention_hours)

    alerts = cfg.qualified(ALERT_HISTORY_TABLE)
    read, synced = _sync(
        spark, lakebase, f"{log}.alert_events", _ALERT_SELECT, alerts, _ALERT_DDL,
        keys=["event_id"], time_column="committed_at", overlap=overlap,
    )
    print(f"{alerts}: read {read} rows from Lakebase, synced through {synced}")
    if synced:
        pruned = lakebase.execute(
            f"DELETE FROM {log}.alert_events WHERE committed_at < %s AND committed_at <= %s", (cutoff, synced)
        )
        print(f"pruned {pruned} alert events older than {cfg.lakebase.log_retention_hours} hours from Lakebase")

    spark.sql(
        f"""CREATE OR REPLACE VIEW {cfg.qualified(ALERT_CURRENT_VIEW)} AS
            SELECT * FROM {alerts}
            QUALIFY row_number() OVER (PARTITION BY alert_id ORDER BY event_seq DESC) = 1"""
    )

    batches = cfg.qualified(BATCH_LOG_TABLE)
    ddl = _batch_log_ddl()
    select = ", ".join(field.split()[0] for field in ddl.split(", "))
    read, synced = _sync(
        spark, lakebase, f"{log}.batch_log", select, batches, ddl,
        keys=["batch_id", "attempt_at"], time_column="attempt_at", overlap=overlap,
    )
    print(f"{batches}: read {read} rows from Lakebase, synced through {synced}")
    if synced:
        pruned = lakebase.execute(
            f"DELETE FROM {log}.batch_log WHERE attempt_at < %s AND attempt_at <= %s", (cutoff, synced)
        )
        print(f"pruned {pruned} batch log rows older than {cfg.lakebase.log_retention_hours} hours from Lakebase")
    lakebase.close()


if __name__ == "__main__":
    main()
