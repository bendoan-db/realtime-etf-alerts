"""etl_reset: truncate the Lakebase state tables for a clean reprocess.

Removes rolling statistics, alert state, and source progress. Alert events and
batch telemetry are kept. Stop the pipeline first; after a reset it warms up
again and re-scores whatever the source replays. Requires `--confirm RESET`.
"""

from __future__ import annotations

from etf_etl.jobs._common import parse_args
from etf_etl.lakebase import Lakebase


def main() -> None:
    cfg, args = parse_args(__doc__, lambda p: p.add_argument("--confirm", default=""))
    if args.confirm != "RESET":
        raise SystemExit("refusing to reset: run the job with the parameter confirm=RESET")
    lakebase = Lakebase(cfg.lakebase)
    lakebase.truncate_state()
    print(f"truncated feature_state, alert_state, source_progress in schema {cfg.lakebase.state_schema}")
    lakebase.close()


if __name__ == "__main__":
    main()
