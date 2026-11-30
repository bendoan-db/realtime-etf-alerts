"""Source readers.

Every source is normalized to the same raw frame (`raw_value`,
`source_partition`, `source_offset`, `source_ts`), so switching `source.type`
changes only the reader. `source_offset` must increase within a partition: the
scoring handler uses it to skip rows it has already processed.
"""

from __future__ import annotations

from etf_etl import simulator
from etf_etl.config import Config


def read_source(spark, cfg: Config):
    """Streaming DataFrame for the configured source."""
    source = cfg.source
    if source.type == "simulator":
        return simulator.streaming_quotes(spark, cfg.simulator)

    if source.type == "kafka":
        reader = (
            spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", source.kafka.bootstrap_servers)
            .option("subscribe", source.kafka.topic)
            .option("startingOffsets", source.kafka.starting_offsets)
            .option("maxOffsetsPerTrigger", source.max_events_per_batch)
        )
        for key, value in source.kafka.options.items():
            reader = reader.option(key, value)
        return reader.load().selectExpr(
            "CAST(value AS STRING) AS raw_value",
            "partition AS source_partition",
            "offset AS source_offset",
            "timestamp AS source_ts",
        )

    # delta: a table that exposes value, partition, offset, timestamp
    return spark.readStream.table(cfg.qualified(source.delta.table)).selectExpr(
        "CAST(value AS STRING) AS raw_value",
        "CAST(partition AS INT) AS source_partition",
        "CAST(offset AS BIGINT) AS source_offset",
        "timestamp AS source_ts",
    )
