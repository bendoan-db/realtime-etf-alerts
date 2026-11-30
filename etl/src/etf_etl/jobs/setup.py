"""etl_setup: create the Unity Catalog schema and the Lakebase schemas and tables.

Idempotent. The Lakebase objects are owned by the identity that runs this job,
so run it as the identity that runs the pipeline.
"""

from __future__ import annotations

from etf_etl.jobs._common import get_spark, parse_args
from etf_etl.lakebase import Lakebase


def main() -> None:
    cfg, _ = parse_args(__doc__)
    spark = get_spark()

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cfg.catalog}.{cfg.schema_}")
    print(f"Unity Catalog schema ready: {cfg.catalog}.{cfg.schema_}")

    lakebase = Lakebase(cfg.lakebase)
    if cfg.lakebase.create_if_missing and lakebase.ensure_project():
        print(f"created Lakebase project {cfg.lakebase.project}")
    lakebase.create_tables()
    tables = lakebase.query(
        """SELECT table_schema, table_name FROM information_schema.tables
           WHERE table_schema IN (%s, %s) ORDER BY 1, 2""",
        (cfg.lakebase.state_schema, cfg.lakebase.log_schema),
    )
    print(f"Lakebase tables ready on {cfg.lakebase.endpoint_path}:")
    for row in tables:
        print(f"  {row['table_schema']}.{row['table_name']}")
    lakebase.close()


if __name__ == "__main__":
    main()
