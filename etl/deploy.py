#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml", "pydantic>=2"]
# ///
"""Deploy the etl bundle with deploy-time values taken from config.yaml.

    uv run deploy.py --target dev --profile <cli-profile>

A few bundle resources need values before any code runs (the pipeline's catalog
and schema, its name, the history-sync schedule). Rather than repeating them in
databricks.yml, this script validates config.yaml, writes those values to the
bundle's variable-overrides file for the target, and runs `databricks bundle
deploy`. Later `databricks bundle run ...` commands pick the same values up.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from etf_etl.config import load_config  # noqa: E402


def bundle_variables(target: str) -> dict[str, str]:
    cfg = load_config(str(ROOT / "config.yaml"), target)
    return {
        "catalog": cfg.catalog,
        "schema": cfg.schema_,
        "pipeline_name": cfg.pipeline.name,
        "history_sync_cron": f"0 0/{cfg.history_sync.interval_minutes} * * * ?",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", "-t", default="dev")
    parser.add_argument("--profile", "-p", default=None, help="Databricks CLI profile")
    parser.add_argument("--no-deploy", action="store_true", help="only write the variable overrides")
    args, passthrough = parser.parse_known_args()

    variables = bundle_variables(args.target)
    overrides = ROOT / ".databricks" / "bundle" / args.target / "variable-overrides.json"
    overrides.parent.mkdir(parents=True, exist_ok=True)
    overrides.write_text(json.dumps(variables, indent=2) + "\n")
    print(f"wrote {overrides.relative_to(ROOT)}: {variables}")
    if args.no_deploy:
        return 0

    command = ["databricks", "bundle", "deploy", "--target", args.target]
    if args.profile:
        command += ["--profile", args.profile]
    return subprocess.call(command + passthrough, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
