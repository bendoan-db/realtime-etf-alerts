"""Lakeflow Spark Declarative Pipeline: ingest, persist, score, alert, narrate.

Two sets of flows read the same source in parallel:

  * durable flows   quotes_raw -> bronze -> silver / dead-letter   (slow trigger)
  * scoring flow    quotes_raw -> quotes_validated -> score_and_alert (fast trigger)

so no Delta commit sits between a quote arriving and its alert. A third flow,
off the alert path, asks the narrative endpoint to explain committed alerts:

  * narrative flow  narrative_ticks (heartbeat) -> narrate_alerts

All logic lives in the `etf_etl` package; this file only wires it to the pipeline.
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

from etf_etl import schema, sources
from etf_etl.config import load_config

CONFIG = load_config(spark.conf.get("etf.config_path"), spark.conf.get("etf.env"))  # noqa: F821
FIELD_MAPPING = CONFIG.source.field_mapping
DURABLE = {"pipelines.trigger.interval": CONFIG.pipeline.durable_trigger_interval}
SCORING = {"pipelines.trigger.interval": CONFIG.pipeline.scoring_trigger_interval}


@dp.temporary_view(name="quotes_raw", comment="Source records, normalized to the raw frame")
def quotes_raw():
    return sources.read_source(spark, CONFIG)  # noqa: F821


# ---- Durable flows ---------------------------------------------------------

@dp.table(
    name="bronze_etf_quotes",
    comment="Raw quote records as received, with source coordinates",
    spark_conf=DURABLE,
)
def bronze_etf_quotes():
    return spark.readStream.table("quotes_raw").withColumn("_ingested_at", F.current_timestamp())  # noqa: F821


@dp.table(
    name="silver_etf_quotes",
    comment="Validated quotes, deduplicated on event_id",
    spark_conf=DURABLE,
)
@dp.expect_all_or_drop(schema.VALIDATION_RULES)
def silver_etf_quotes():
    parsed = schema.parse_quotes(spark.readStream.table("bronze_etf_quotes"), FIELD_MAPPING)  # noqa: F821
    return (
        parsed.withWatermark("source_ts", CONFIG.pipeline.dedup_watermark)
        .dropDuplicatesWithinWatermark(["event_id"])
        .drop("raw_value")
    )


@dp.table(
    name="etf_quotes_dlq",
    comment="Records that failed validation, with the rules they failed",
    spark_conf=DURABLE,
)
def etf_quotes_dlq():
    parsed = schema.parse_quotes(spark.readStream.table("bronze_etf_quotes"), FIELD_MAPPING)  # noqa: F821
    return parsed.where(f"NOT ({schema.valid_condition()})").selectExpr(
        f"{schema.errors_expression()} AS errors",
        "raw_value", "source_partition", "source_offset", "source_ts",
        "current_timestamp() AS _ingested_at",
    )


# ---- Scoring flow ----------------------------------------------------------

@dp.temporary_view(name="quotes_validated", comment="Valid quotes straight from the source, for scoring")
def quotes_validated():
    parsed = schema.parse_quotes(spark.readStream.table("quotes_raw"), FIELD_MAPPING)  # noqa: F821
    return parsed.where(schema.valid_condition()).selectExpr(
        "event_id", "etf_id", "venue", "msg_type", "bid", "ask", "bid_size", "ask_size",
        "unix_micros(event_time) AS event_time_us",
        "source_partition", "source_offset",
        "unix_micros(source_ts) AS source_ts_us",
    )


def _scoring_handler(config_json: str):
    """Build the foreachBatch function. The configuration travels in the closure."""
    def score_and_alert(df, batch_id):
        from etf_etl.scoring import get_processor

        get_processor(config_json).process_batch(df, batch_id)
    return score_and_alert


dp.foreach_batch_sink(name="score_and_alert")(_scoring_handler(CONFIG.to_json()))


@dp.append_flow(target="score_and_alert", name="score_quotes", spark_conf=SCORING)
def score_quotes():
    return spark.readStream.table("quotes_validated")  # noqa: F821


# ---- Narrative dispatch flow -------------------------------------------------
#
# Off the alert path. The source is a heartbeat with no data in it: each
# micro-batch asks the narrative endpoint to explain the alert events that have
# been committed to Lakebase and have no narrative yet.

if CONFIG.narratives.enabled:

    @dp.temporary_view(name="narrative_ticks", comment="Heartbeat for the narrative dispatch flow")
    def narrative_ticks():
        return spark.readStream.format("rate").option("rowsPerSecond", 1).load()  # noqa: F821

    def _narrative_handler(config_json: str):
        """Build the foreachBatch function. The configuration travels in the closure."""
        def narrate_alerts(df, batch_id):
            from etf_etl.narratives import get_dispatcher

            get_dispatcher(config_json).drain()
        return narrate_alerts

    dp.foreach_batch_sink(name="narrate_alerts")(_narrative_handler(CONFIG.to_json()))

    @dp.append_flow(
        target="narrate_alerts", name="dispatch_narratives",
        spark_conf={"pipelines.trigger.interval": CONFIG.narratives.poll_interval},
    )
    def dispatch_narratives():
        return spark.readStream.table("narrative_ticks")  # noqa: F821
