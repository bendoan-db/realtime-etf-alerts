"""etl_validate: contract and acceptance checks against the running pipeline.

Prints one line per check (PASS, FAIL, or SKIP with the reason) and fails the
job if any check fails. Detection checks use the simulator's ground truth and
are skipped for other sources.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from etf_etl import schema, simulator
from etf_etl.alerts import MODEL_ALERT, RULE_ALERT
from etf_etl.config import Config
from etf_etl.features import FEATURE_COLUMNS, QUOTE_COLUMNS, SCORING_COLUMNS, replay
from etf_etl.jobs._common import get_spark, parse_args, table_exists, write_ground_truth
from etf_etl.lakebase import Lakebase
from etf_etl.narratives import to_request
from etf_etl.serving_client import CircuitBreaker, EndpointClient, LocalModel

GRACE_SECONDS = 5.0         # an alert may trail the anomaly that caused it by a batch or two
SETTLE_SECONDS = 30.0       # ignore the most recent moments, which may still be in flight
NARRATIVE_SETTLE_SECONDS = 60.0     # an alert event this recent may still be waiting for its narrative


@dataclass
class Check:
    name: str
    status: str             # PASS | FAIL | SKIP
    detail: str


def _utc(epoch_s: float) -> datetime:
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc)


# ---- contracts -----------------------------------------------------------

def check_contracts(cfg: Config) -> list[Check]:
    """Both endpoints exist, and every input they require is produced by the pipeline."""
    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound

    mlflow.set_registry_uri("databricks-uc")
    w = WorkspaceClient()
    checks = []
    for label, endpoint in (("rules", cfg.scoring.rules), ("model", cfg.scoring.model)):
        name = f"contract: {label} endpoint"
        if not endpoint.enabled:
            checks.append(Check(name, "SKIP", "disabled in config"))
            continue
        try:
            details = w.serving_endpoints.get(endpoint.endpoint_name)
        except NotFound:
            checks.append(Check(name, "FAIL", f"endpoint {endpoint.endpoint_name} does not exist"))
            continue
        entities = (details.config.served_entities or []) if details.config else []
        if not entities:
            checks.append(Check(name, "FAIL", f"endpoint {endpoint.endpoint_name} has no active configuration"))
            continue
        entity = entities[0]
        signature = mlflow.models.get_model_info(f"models:/{entity.entity_name}/{entity.entity_version}").signature
        missing = [c for c in signature.inputs.required_input_names() if c not in SCORING_COLUMNS]
        if missing:
            checks.append(Check(name, "FAIL", f"{entity.entity_name}/{entity.entity_version} needs {missing}"))
        else:
            checks.append(Check(
                name, "PASS",
                f"{endpoint.endpoint_name} serves {entity.entity_name}/{entity.entity_version}; "
                f"all {len(signature.inputs.input_names())} inputs are produced by the pipeline",
            ))
    return checks


# ---- latency -------------------------------------------------------------

def check_latency(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    row = lakebase.query(
        f"""SELECT count(*) AS n,
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS p50,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY ms) AS p95
            FROM (SELECT extract(epoch FROM committed_at - trigger_source_ts) * 1000 AS ms
                  FROM {cfg.lakebase.log_schema}.alert_events
                  WHERE committed_at >= %s AND event_type = 'raised') e""",
        (since,),
    )[0]
    if not row["n"]:
        return Check("latency", "FAIL", "no alerts were raised in the validation window")
    limits = cfg.validation
    ok = row["p50"] <= limits.latency_p50_ms and row["p95"] <= limits.latency_p95_ms
    return Check(
        "latency", "PASS" if ok else "FAIL",
        f"source to alert commit over {row['n']} alerts: p50 {row['p50']:.0f} ms (limit {limits.latency_p50_ms:.0f}), "
        f"p95 {row['p95']:.0f} ms (limit {limits.latency_p95_ms:.0f})",
    )


# ---- detection against simulator ground truth ------------------------------

def _anomalies_with_quotes(cfg: Config, truth: pd.DataFrame) -> pd.DataFrame:
    """Keep anomalies during which the simulator emitted at least one valid quote for the key."""
    keep = []
    for anomaly in truth.itertuples():
        start, end = anomaly.start_time.timestamp(), anomaly.end_time.timestamp()
        first = int(start * simulator.TICKS_PER_SECOND)
        last = int(end * simulator.TICKS_PER_SECOND) + 2
        ticks = pd.DataFrame({"tick": range(first, last + 1)})
        ticks["source_ts"] = pd.to_datetime(ticks["tick"] * 100, unit="ms")
        raw = simulator.generate_quotes(ticks, cfg.simulator)
        needle = f'"etf_id":"{anomaly.etf_id}","venue":"{anomaly.venue}"'
        offsets = raw.loc[raw["raw_value"].str.contains(needle, regex=False), "source_offset"]
        keep.append(bool(((offsets >= start * 1e6) & (offsets < end * 1e6)).any()))
    return truth[keep]


def check_detection(cfg: Config, spark, lakebase: Lakebase, window_minutes: float) -> list[Check]:
    if cfg.source.type != "simulator":
        return [Check("detection", "SKIP", "ground truth is only available for the simulator source")]

    now = time.time()
    start, end = now - window_minutes * 60, now - SETTLE_SECONDS
    write_ground_truth(spark, cfg, start, end)
    truth = simulator.anomaly_schedule(cfg.simulator, start, end)
    truth = truth[(truth["start_time"] >= _utc(start)) & (truth["end_time"] <= _utc(end))]
    truth = _anomalies_with_quotes(cfg, truth)
    if truth.empty:
        return [Check("detection", "SKIP", "no injected anomalies with quotes in the validation window")]

    alerts = pd.DataFrame(lakebase.query(
        f"""SELECT etf_id, venue, alert_type, max_priority, first_fired, last_fired
            FROM {cfg.lakebase.state_schema}.alert_state
            WHERE last_fired >= %s AND first_fired <= %s""",
        (_utc(start), _utc(end)),
    ), columns=["etf_id", "venue", "alert_type", "max_priority", "first_fired", "last_fired"])
    top_priority = min(cfg.alerting.priority_by_abs_z)
    detectors = {
        "rule, any priority": alerts[alerts["alert_type"] == RULE_ALERT],
        f"rule, priority {top_priority}": alerts[
            (alerts["alert_type"] == RULE_ALERT) & (alerts["max_priority"] == top_priority)
        ],
        "model": alerts[alerts["alert_type"] == MODEL_ALERT],
    }
    grace = timedelta(seconds=GRACE_SECONDS)

    def overlaps(alert_rows: pd.DataFrame, anomaly) -> bool:
        rows = alert_rows[(alert_rows["etf_id"] == anomaly.etf_id) & (alert_rows["venue"] == anomaly.venue)]
        return bool(((rows["first_fired"] <= anomaly.end_time + grace) & (rows["last_fired"] >= anomaly.start_time)).any())

    kinds = sorted(truth["kind"].unique())
    recalls: dict[str, dict[str, float]] = {}
    lines = [f"{len(truth)} injected anomalies with quotes: " + ", ".join(
        f"{kind} {int((truth['kind'] == kind).sum())}" for kind in kinds
    )]
    for label, rows in detectors.items():
        recalls[label] = {
            kind: sum(overlaps(rows, a) for a in truth[truth["kind"] == kind].itertuples())
            / int((truth["kind"] == kind).sum())
            for kind in kinds
        }
        in_window = rows[(rows["first_fired"] >= _utc(start)) & (rows["first_fired"] < _utc(end))]
        true_positives = sum(
            any(
                a.etf_id == alert.etf_id and a.venue == alert.venue
                and alert.first_fired <= a.end_time + grace and alert.last_fired >= a.start_time
                for a in truth.itertuples()
            )
            for alert in in_window.itertuples()
        )
        precision = true_positives / len(in_window) if len(in_window) else float("nan")
        lines.append(
            f"{label}: {len(in_window)} alerts, precision {precision:.2f}, recall "
            + ", ".join(f"{kind} {recalls[label][kind]:.2f}" for kind in kinds)
        )

    checks = []
    spike_recall = recalls[f"rule, priority {top_priority}"].get("PRICE_SPIKE")
    if spike_recall is None:
        checks.append(Check("rule recall", "SKIP", "no PRICE_SPIKE anomalies in the validation window"))
    else:
        limit = cfg.validation.min_recall_price_spike
        checks.append(Check(
            "rule recall", "PASS" if spike_recall >= limit else "FAIL",
            f"PRICE_SPIKE anomalies covered by a priority-{top_priority} {RULE_ALERT} alert: "
            f"{spike_recall:.2f} (limit {limit:.2f})",
        ))
    if detectors["model"].empty:
        checks.append(Check("model evaluation", "SKIP", "no model alerts in the validation window"))
    else:
        checks.append(Check("model evaluation", "PASS", "see the detection summary"))
    checks.append(Check("detection summary", "PASS", " | ".join(lines)))
    return checks


# ---- explanations and event integrity --------------------------------------

def check_explanations(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    row = lakebase.query(
        f"""SELECT count(*) AS n,
                   count(*) FILTER (
                       WHERE coalesce(jsonb_typeof(payload->'shap_values'), 'null') <> 'object'
                          OR coalesce(jsonb_array_length(nullif(payload->'shap_reason_codes', 'null')), 0) = 0
                   ) AS unexplained
            FROM {cfg.lakebase.log_schema}.alert_events
            WHERE committed_at >= %s AND alert_type = %s""",
        (since, MODEL_ALERT),
    )[0]
    if not row["n"]:
        return Check("explanations", "SKIP", "no model alert events in the validation window")
    return Check(
        "explanations", "PASS" if row["unexplained"] == 0 else "FAIL",
        f"{row['n'] - row['unexplained']} of {row['n']} {MODEL_ALERT} events carry SHAP values and reason codes",
    )


def check_event_integrity(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    """Each alert has exactly one `raised` event and gap-free sequence numbers."""
    log = cfg.lakebase.log_schema
    row = lakebase.query(
        f"""SELECT count(*) AS alerts, count(*) FILTER (WHERE raised <> 1 OR max_seq <> n) AS broken
            FROM (SELECT alert_id,
                         count(*) FILTER (WHERE event_type = 'raised') AS raised,
                         min(event_seq) AS min_seq, max(event_seq) AS max_seq, count(*) AS n
                  FROM {log}.alert_events WHERE committed_at >= %s GROUP BY alert_id) a
            WHERE min_seq = 1""",
        (since,),
    )[0]
    skipped = lakebase.query(
        f"SELECT coalesce(sum(n_skipped), 0) AS n FROM {log}.batch_log WHERE attempt_at >= %s", (since,)
    )[0]["n"]
    if not row["alerts"]:
        return Check("event integrity", "SKIP", "no alerts were raised in the validation window")
    return Check(
        "event integrity", "PASS" if row["broken"] == 0 else "FAIL",
        f"{row['alerts'] - row['broken']} of {row['alerts']} alerts have one `raised` event and gap-free "
        f"sequence numbers; {skipped} replayed rows were skipped by the offset guard",
    )


# ---- fallback parity -------------------------------------------------------

def _sample_scoring_frame(cfg: Config, rows: int = 500) -> pd.DataFrame:
    """A realistic scoring frame, built with the simulator and the feature library."""
    end = time.time() - 60
    ticks = pd.DataFrame({"tick": range(int((end - 300) * 10), int(end * 10))})
    ticks["source_ts"] = pd.to_datetime(ticks["tick"] * 100, unit="ms")
    records = []
    for value in simulator.generate_quotes(ticks, cfg.simulator)["raw_value"]:
        record = json.loads(value)
        if record.get("bid", 0) > 0 and record["ask"] >= record["bid"] and record["event_time"].endswith("Z"):
            records.append(record)
    quotes = pd.DataFrame(records)
    quotes["event_time"] = pd.to_datetime(quotes["event_time"], utc=True)
    quotes[["bid_size", "ask_size"]] = quotes[["bid_size", "ask_size"]].astype("float64")
    features = replay(quotes[QUOTE_COLUMNS], cfg.features)
    return features[features["warm"]][SCORING_COLUMNS].tail(rows).reset_index(drop=True)


def check_fallback_parity(cfg: Config) -> Check:
    rules = cfg.scoring.rules
    if not rules.enabled or rules.on_failure != "local_model":
        return Check("fallback parity", "SKIP", "the in-process rules fallback is not configured")
    frame = _sample_scoring_frame(cfg)
    breaker = CircuitBreaker(cfg.scoring.circuit_breaker.failures, cfg.scoring.circuit_breaker.retry_after_seconds)
    # A generous timeout: this compares outputs, it does not measure latency.
    remote = EndpointClient(rules.endpoint_name, 30_000, cfg.scoring.max_rows_per_request, breaker).score(frame)
    local = LocalModel(cfg.qualified(rules.fallback_model), rules.fallback_alias, "rules_version").score(frame)
    same = (
        list(remote["alert"]) == list(local["alert"])
        and [list(b) for b in remote["breaches"]] == [list(b) for b in local["breaches"]]
        and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(remote["max_abs_z"], local["max_abs_z"]))
    )
    versions = (set(remote["rules_version"]), set(local["rules_version"]))
    return Check(
        "fallback parity", "PASS" if same and versions[0] == versions[1] else "FAIL",
        f"endpoint and in-process model agree on {len(frame)} quotes ({int(remote['alert'].sum())} alerts); "
        f"versions {sorted(versions[0])} vs {sorted(versions[1])}",
    )


# ---- feature consistency ---------------------------------------------------

def check_feature_consistency(cfg: Config, spark, lakebase: Lakebase, since: datetime) -> Check:
    """Features served to the endpoints equal the features published for training."""
    table = cfg.qualified(cfg.feature_table.name)
    if not table_exists(spark, table):
        return Check("feature consistency", "SKIP", f"{table} does not exist; run etl_build_features")
    events = lakebase.query(
        f"""SELECT payload->>'trigger_event_id' AS event_id, payload->'features' AS features
            FROM {cfg.lakebase.log_schema}.alert_events
            WHERE committed_at >= %s ORDER BY committed_at DESC LIMIT 2000""",
        (since,),
    )
    served = {e["event_id"]: e["features"] for e in events if e["event_id"] and e["features"]}
    if not served:
        return Check("feature consistency", "SKIP", "no alert events in the validation window")
    features = spark.table(table)
    published = (
        features.where(features["event_id"].isin(list(served))).select("event_id", *FEATURE_COLUMNS).toPandas()
    )
    if published.empty:
        return Check(
            "feature consistency", "SKIP",
            f"{table} does not cover the validation window; run etl_build_features and validate again",
        )
    compared, outside, worst = 0, 0, {}
    for row in published.to_dict("records"):
        for name in FEATURE_COLUMNS:
            online, offline = served[row["event_id"]].get(name), row[name]
            if online is None or offline is None:
                continue
            difference = abs(online - offline)
            compared += 1
            worst[name] = max(worst.get(name, 0.0), difference)
            if difference > 0.02 + 0.02 * abs(offline):
                outside += 1
    share = 1 - outside / compared if compared else 0.0
    largest = ", ".join(f"{name} {value:.3g}" for name, value in sorted(worst.items(), key=lambda kv: -kv[1])[:3])
    return Check(
        "feature consistency", "PASS" if share >= 0.99 else "FAIL",
        f"{share:.1%} of {compared} feature values on {len(published)} alerting quotes match the feature table "
        f"within tolerance; largest differences: {largest}",
    )


# ---- data quality ------------------------------------------------------------

def check_data_quality(cfg: Config, spark, since: datetime) -> Check:
    silver, dlq = cfg.qualified("silver_etf_quotes"), cfg.qualified("etf_quotes_dlq")
    if not (table_exists(spark, silver) and table_exists(spark, dlq)):
        return Check("data quality", "SKIP", "silver and dead-letter tables do not exist yet")
    stamp = f"timestamp_micros({int(since.timestamp() * 1e6)})"
    recent = spark.table(silver).where(f"source_ts >= {stamp}")
    n_silver = recent.count()
    n_invalid = recent.where(f"NOT ({schema.valid_condition()})").count()
    dead = spark.table(dlq).where(f"source_ts >= {stamp}")
    n_dead, n_unexplained = dead.count(), dead.where("size(errors) = 0").count()
    expects_dead = cfg.source.type == "simulator" and cfg.simulator.malformed_rate > 0
    ok = n_invalid == 0 and n_unexplained == 0 and n_silver > 0 and (n_dead > 0 or not expects_dead)
    return Check(
        "data quality", "PASS" if ok else "FAIL",
        f"{n_silver:,} silver rows with {n_invalid} violating validation; {n_dead} dead-letter rows, "
        f"{n_unexplained} without a recorded error",
    )


# ---- narratives ----------------------------------------------------------------

def check_narrative_contract(cfg: Config, lakebase: Lakebase) -> Check:
    """The narrative endpoint exists and returns a narrative for a real alert payload."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound

    name, settings = "contract: narrative endpoint", cfg.narratives
    try:
        WorkspaceClient().serving_endpoints.get(settings.endpoint_name)
    except NotFound:
        return Check(name, "FAIL", f"endpoint {settings.endpoint_name} does not exist")
    events = lakebase.query(
        f"SELECT event_id, payload FROM {cfg.lakebase.log_schema}.alert_events ORDER BY committed_at DESC LIMIT 1"
    )
    if not events:
        return Check(name, "SKIP", "there is no alert event to send")
    breaker = CircuitBreaker(cfg.scoring.circuit_breaker.failures, cfg.scoring.circuit_breaker.retry_after_seconds)
    client = EndpointClient(settings.endpoint_name, int(settings.timeout_seconds * 1000), 1, breaker)
    row = client.score(to_request(events)).to_dict("records")[0]
    narrative = row.get("narrative")
    ok = isinstance(narrative, str) and bool(narrative.strip())
    reason = f"; {row.get('error')}" if isinstance(row.get("error"), str) else ""
    return Check(
        name, "PASS" if ok else "FAIL",
        f"{settings.endpoint_name} serves {row.get('narrative_version')}; alert event {events[0]['event_id']} got "
        + (f"a narrative from {row.get('narrative_source')}{reason}" if ok else f"no narrative{reason}"),
    )


def check_narrative_coverage(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    """Eligible alert events have a narrative, and narratives are coming from the LLM."""
    log, settings = cfg.lakebase.log_schema, cfg.narratives
    if not lakebase.narrative_tables_exist():
        return Check("narrative coverage", "FAIL", "the narrative dispatch flow has not created its tables")
    row = lakebase.query(
        f"""SELECT count(*) AS eligible,
                   count(n.event_id) FILTER (WHERE n.status = 'complete') AS complete,
                   count(n.event_id) FILTER (WHERE n.narrative_source = 'llm') AS from_llm,
                   count(n.event_id) FILTER (WHERE n.narrative_source = 'template') AS from_template,
                   count(n.event_id) FILTER (WHERE n.status = 'failed') AS failed
            FROM {log}.alert_events e
            LEFT JOIN {log}.alert_narratives n ON n.event_id = e.event_id
            WHERE e.committed_at >= %s AND e.committed_at <= now() - make_interval(secs => %s)
              AND e.event_type = ANY(%s) AND e.priority = ANY(%s)""",
        (since, NARRATIVE_SETTLE_SECONDS, list(settings.events), list(settings.priorities)),
    )[0]
    if not row["eligible"]:
        return Check("narrative coverage", "SKIP", "no eligible alert events in the validation window")
    reasons = lakebase.query(
        f"""SELECT split_part(error, ':', 1) AS reason, count(*) AS n
            FROM {log}.alert_narratives WHERE created_at >= %s AND error IS NOT NULL
            GROUP BY 1 ORDER BY 2 DESC LIMIT 3""",
        (since,),
    )
    share = row["complete"] / row["eligible"]
    ok = share >= cfg.validation.min_narrative_coverage and row["from_llm"] > 0
    fallbacks = ", ".join(f"{r['reason']} {r['n']}" for r in reasons) or "none"
    return Check(
        "narrative coverage", "PASS" if ok else "FAIL",
        f"{row['complete']} of {row['eligible']} eligible alert events have a narrative ({share:.1%}, limit "
        f"{cfg.validation.min_narrative_coverage:.0%}): {row['from_llm']} from the LLM, {row['from_template']} from "
        f"the template, {row['failed']} failed; reasons the LLM text was not used: {fallbacks}",
    )


def check_narrative_latency(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    row = lakebase.query(
        f"""SELECT count(*) AS n,
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY s) AS p50,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY s) AS p95,
                   avg(generation_ms) AS generation_ms
            FROM (SELECT extract(epoch FROM created_at - alert_committed_at) AS s, generation_ms
                  FROM {cfg.lakebase.log_schema}.alert_narratives
                  WHERE created_at >= %s AND status = 'complete') n""",
        (since,),
    )[0]
    if not row["n"]:
        return Check("narrative latency", "SKIP", "no narratives were written in the validation window")
    limit = cfg.validation.narrative_latency_p95_s
    return Check(
        "narrative latency", "PASS" if row["p95"] <= limit else "FAIL",
        f"alert commit to narrative commit over {row['n']} narratives: p50 {row['p50']:.1f} s, "
        f"p95 {row['p95']:.1f} s (limit {limit:g}); mean generation {row['generation_ms'] or 0:.0f} ms",
    )


def check_alert_path_timings(cfg: Config, lakebase: Lakebase, since: datetime) -> Check:
    """Scoring-handler timings with the narrative flow running, for comparison with a run without it."""
    log = cfg.lakebase.log_schema
    steps = ["collect", "load", "features", "rules", "model", "decide", "commit", "total"]
    row = lakebase.query(
        f"""SELECT count(*) AS n, percentile_cont(0.95) WITHIN GROUP (ORDER BY ms_total) AS p95_total,
                   {', '.join(f'avg(ms_{step}) AS ms_{step}' for step in steps)}
            FROM {log}.batch_log WHERE attempt_at >= %s AND n_scored > 0""",
        (since,),
    )[0]
    if not row["n"]:
        return Check("alert path timings", "SKIP", "no scored batches in the validation window")
    drains = lakebase.query(
        f"""SELECT count(*) AS n, count(error) AS errors, avg(ms_endpoint) AS ms_endpoint
            FROM {log}.narrative_log WHERE drain_at >= %s""",
        (since,),
    )[0]
    return Check(
        "alert path timings", "PASS",
        f"scoring handler over {row['n']} batches with the narrative flow running: mean {row['ms_total']:.0f} ms, "
        f"p95 {row['p95_total']:.0f} ms ("
        + ", ".join(f"{step} {row['ms_' + step]:.0f}" for step in steps[:-1])
        + f"); {drains['n']} narrative drains, {drains['errors']} with an error, "
        + (f"mean endpoint call {drains['ms_endpoint']:.0f} ms" if drains["ms_endpoint"] is not None else "no endpoint calls"),
    )


def main() -> None:
    cfg, args = parse_args(__doc__, lambda p: p.add_argument(
        "--window-minutes", default="", help="minutes to look back (default: validation.window_minutes)"
    ))
    spark = get_spark()
    lakebase = Lakebase(cfg.lakebase)
    window = float(args.window_minutes) if args.window_minutes else cfg.validation.window_minutes
    since = _utc(time.time() - window * 60)

    def run(name: str, check) -> list[Check]:
        try:
            result = check()
            return result if isinstance(result, list) else [result]
        except Exception as error:      # one broken check must not hide the others
            return [Check(name, "FAIL", f"{type(error).__name__}: {error}")]

    checks: list[Check] = []
    checks += run("contracts", lambda: check_contracts(cfg))
    checks += run("latency", lambda: check_latency(cfg, lakebase, since))
    checks += run("detection", lambda: check_detection(cfg, spark, lakebase, window))
    checks += run("explanations", lambda: check_explanations(cfg, lakebase, since))
    checks += run("event integrity", lambda: check_event_integrity(cfg, lakebase, since))
    checks += run("fallback parity", lambda: check_fallback_parity(cfg))
    checks += run("feature consistency", lambda: check_feature_consistency(cfg, spark, lakebase, since))
    checks += run("data quality", lambda: check_data_quality(cfg, spark, since))
    if cfg.narratives.enabled:
        checks += run("contract: narrative endpoint", lambda: check_narrative_contract(cfg, lakebase))
        checks += run("narrative coverage", lambda: check_narrative_coverage(cfg, lakebase, since))
        checks += run("narrative latency", lambda: check_narrative_latency(cfg, lakebase, since))
        checks += run("alert path timings", lambda: check_alert_path_timings(cfg, lakebase, since))
    else:
        checks.append(Check("narratives", "SKIP", "narratives.enabled is false"))
    lakebase.close()

    print(f"etl_validate: window {window:g} minutes, since {since.isoformat()}")
    for check in checks:
        print(f"[{check.status}] {check.name}: {check.detail}")
    failed = [c.name for c in checks if c.status == "FAIL"]
    print(json.dumps({"passed": sum(c.status == "PASS" for c in checks),
                      "skipped": sum(c.status == "SKIP" for c in checks), "failed": failed}))
    if failed:
        raise SystemExit(f"validation failed: {failed}")


if __name__ == "__main__":
    main()
