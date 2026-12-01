# Real-time ETF alerts

A template for low-latency ETF price surveillance on Databricks. Simulated quotes are ingested with Spark Structured Streaming, scored every second by a rules function and an anomaly model served from Model Serving, and turned into alerts whose state lives in Lakebase. Each alert then gets a short plain-language narrative, written by an LLM off the alert path.

## Architecture

```mermaid
flowchart LR
  SRC["Quote source<br/>simulator,<br/>Kafka or Delta"]

  subgraph ETL["etl/ · etf_alerting pipeline"]
    SCORE["Scoring flow<br/>every second<br/>features → score<br/>→ alert lifecycle"]
    NARR["Narrative flow<br/>every second<br/>new alerts →<br/>narratives"]
    DURABLE["Durable flows<br/>every minute<br/>bronze → silver,<br/>dead-letter"]
  end

  subgraph RULES["rule-based-alerts/"]
    REP["etf-rules endpoint<br/>±2σ price band"]
  end

  subgraph ML["ml-alerts/"]
    MEP["etf-anomaly endpoint<br/>Isolation Forest<br/>+ SHAP"]
  end

  subgraph NG["narrative-generation/"]
    NEP["etf-narratives endpoint<br/>facts → LLM →<br/>checked narrative"]
  end

  LLM["LLM endpoint<br/>Foundation Model API"]
  LB[("Lakebase<br/>rolling state<br/>alert state<br/>alert events<br/>narratives")]
  DELTA[("Delta<br/>bronze · silver<br/>dead-letter<br/>gold_quote_features")]
  HIST[("Delta<br/>gold_alert_history<br/>gold_alert_narratives<br/>pipeline_batch_log")]
  USERS["Apps · APIs<br/>dashboards"]

  SRC ==> SCORE
  SCORE <== "quotes +<br/>statistics" ==> REP
  SCORE <== "features" ==> MEP
  SCORE <== "state +<br/>alerts" ==> LB
  LB ==> USERS

  LB -- "new alert<br/>events" --> NARR
  NARR -- "narratives" --> LB
  NARR <-- "alert<br/>payloads" --> NEP
  NEP <--> LLM

  SRC -.-> DURABLE
  DURABLE -.-> DELTA
  DELTA -. "training<br/>data" .-> MEP
  LB -. "history<br/>sync" .-> HIST
```

- **Thick arrows are the alert path.** Every second the scoring flow reads its rolling state from Lakebase, computes features, calls both endpoints, and commits the new state and any alerts in one transaction. Nothing on this path writes to Delta.
- **Thin arrows are the narrative path.** A separate flow picks up alert events that are already committed, sends each payload to the narrative endpoint, and stores the narrative it gets back. The endpoint turns the payload into facts, asks an LLM to write them up, and checks the reply. An alert is visible before its narrative is requested, so a slow or unavailable LLM delays narratives and nothing else.
- **Dotted arrows are off the alert path.** The durable flows persist every quote. `etl_build_features` turns silver quotes into `gold_quote_features`, which `ml_train_deploy` trains on. `etl_history_sync` copies alert events, narratives, and batch telemetry from Lakebase to Delta.
- **All three models are registered in Unity Catalog** and deployed by their own jobs (`rules_deploy`, `ml_train_deploy`, `narrative_deploy`). If the rules endpoint is unavailable the pipeline scores with the registered rules model in-process; if the anomaly endpoint is unavailable it carries on with rules only; if the narrative endpoint is unavailable, alerts wait for their narratives.

## Components

| Directory | What it is | Deploys |
|---|---|---|
| `rule-based-alerts/` | The ±2σ price-band rule as a served function | `rules_deploy` job, `etf-rules` endpoint |
| `etl/` | Simulator, streaming pipeline, alert lifecycle | `etf_alerting` pipeline, five `etl_*` jobs |
| `ml-alerts/` | Anomaly model with SHAP explanations | `ml_train_deploy` job, `etf-anomaly` endpoint |
| `narrative-generation/` | Plain-language narrative for each alert, written by an LLM | `narrative_deploy` job, `etf-narratives` endpoint |

Each directory is its own Databricks Asset Bundle with its own `config.yaml`, Python package, and tests. They share no code. They meet at three endpoint contracts and one feature table:

| Contract | Provider | Consumer |
|---|---|---|
| Rules endpoint request and response | `rule-based-alerts` | `etl` |
| Anomaly endpoint request and response | `ml-alerts` | `etl` |
| Feature table `gold_quote_features` | `etl` | `ml-alerts` |
| Narrative endpoint request and response; the request carries the alert event payload | `narrative-generation` | `etl` |

Example payloads for the endpoint contracts are in each directory's `tests/fixtures/`.

## Prerequisites

- A Databricks workspace with serverless compute, Unity Catalog, Model Serving, and Lakebase
- A chat model serving endpoint the deploying identity can query, for the narratives. The default is the Foundation Model API endpoint `databricks-claude-sonnet-5-5`
- A Unity Catalog catalog you can create a schema in, and a Lakebase project you can create schemas in
- Databricks CLI (tested with v1.20.0) with a configured profile
- [uv](https://docs.astral.sh/uv/) for building the wheels and running tests

## Configure

Edit the `config.yaml` in each directory. For a first deployment only a few values matter:

| File | Keys |
|---|---|
| all four | `catalog`, `schema` (must match across the four files) |
| `etl/config.yaml` | `lakebase.project`, and `branch` / `endpoint` if they are not `production` / `primary` |
| `narrative-generation/config.yaml` | `llm.endpoint_name`, if you want a different LLM (with its request settings in `llm.request`) |

Names that one component declares and another references (endpoint names, the rules model name, the feature table) already agree in the shipped files. If you rename one, change it on both sides:

| Value | Declared in | Referenced in |
|---|---|---|
| Rules endpoint | `rule-based-alerts`: `endpoint_name` | `etl`: `scoring.rules.endpoint_name` |
| Rules model and alias | `rule-based-alerts`: `model_name`, `model_alias` | `etl`: `scoring.rules.fallback_model`, `fallback_alias` |
| Anomaly endpoint | `ml-alerts`: `endpoint_name` | `etl`: `scoring.model.endpoint_name` |
| Feature table | `etl`: `feature_table.name` | `ml-alerts`: `training.feature_table` |
| Feature names | `etl` (feature table columns) | `ml-alerts`: `model.features` |
| Narrative endpoint | `narrative-generation`: `endpoint_name` | `etl`: `narratives.endpoint_name` |

Top-level keys are defaults; `environments.<target>` overrides them for a bundle target. The workspace and run-as identity are bundle settings in each `databricks.yml`.

## Deploy

Run these in order, replacing `<profile>` with your CLI profile. The order matters only the first time.

```bash
# 1. Rules function (about 8 minutes, most of it the endpoint build)
cd rule-based-alerts
databricks bundle deploy -t dev -p <profile>
databricks bundle run rules_deploy -t dev -p <profile>

# 2. Pipeline. Deploying starts it; it runs rules-only until step 3 finishes.
cd ../etl
uv run deploy.py --target dev --profile <profile>
databricks bundle run etl_setup -t dev -p <profile>
databricks bundle run etl_build_features -t dev -p <profile>

# 3. Anomaly model (about 10 minutes). The running pipeline picks the endpoint up by itself.
cd ../ml-alerts
databricks bundle deploy -t dev -p <profile>
databricks bundle run ml_train_deploy -t dev -p <profile>

# 4. Narratives (about 10 minutes). The running pipeline picks the endpoint up by itself
#    and narrates the alerts of the last 30 minutes.
cd ../narrative-generation
databricks bundle deploy -t dev -p <profile>
databricks bundle run narrative_deploy -t dev -p <profile>

# 5. Check everything end to end
cd ../etl
databricks bundle run etl_validate -t dev -p <profile>
```

Steps 3 and 4 do not depend on each other and can run at the same time.

`etl/deploy.py` exists because the pipeline resource needs `catalog`, `schema`, its name, and the history-sync schedule at deploy time. It reads them from `etl/config.yaml`, writes them to the bundle's variable-overrides file, and runs `databricks bundle deploy`. Re-run it after changing any of those values.

## Where to look

| What | Where |
|---|---|
| Current alerts | Lakebase `etf.alert_state` (one row per alert) |
| Alert events with payloads, reason codes, SHAP values | Lakebase `etf_log.alert_events`; Delta `gold_alert_history`, view `gold_alert_current` |
| Narratives, one per narrated alert event | Lakebase `etf_log.alert_narratives`; Delta `gold_alert_narratives` |
| Per-batch counts and timings | Lakebase `etf_log.batch_log`; Delta `pipeline_batch_log` |
| Narrative dispatch counts, timings, and endpoint errors | Lakebase `etf_log.narrative_log` |
| Quotes | Delta `bronze_etf_quotes`, `silver_etf_quotes`, `etf_quotes_dlq` |
| Training data and ground truth | Delta `gold_quote_features`, `sim_injected_anomalies` |

Source-to-alert latency for the last ten minutes, from Lakebase:

```sql
SELECT percentile_cont(0.5)  WITHIN GROUP (ORDER BY committed_at - trigger_source_ts) AS p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY committed_at - trigger_source_ts) AS p95
FROM etf_log.alert_events
WHERE event_type = 'raised' AND committed_at > now() - interval '10 minutes';
```

Current alerts with their latest narrative, from Lakebase:

```sql
SELECT s.etf_id, s.venue, s.alert_type, s.max_priority, s.last_fired, n.narrative
FROM etf.alert_state s
LEFT JOIN LATERAL (
    SELECT narrative FROM etf_log.alert_narratives
    WHERE alert_id = s.alert_id AND status = 'complete'
    ORDER BY event_seq DESC LIMIT 1
) n ON true
WHERE s.last_fired > now() - interval '15 minutes'
ORDER BY s.max_priority, s.last_fired DESC;
```

## Common changes

| To | Do |
|---|---|
| Change the rule threshold | Edit `rules.price_band.sigma_threshold` in `rule-based-alerts/config.yaml`, re-run `rules_deploy`. The stream keeps running. |
| Retrain the model | Run `etl_build_features`, then `ml_train_deploy`. The stream keeps running. |
| Change the alert threshold or features of the model | Edit `model` in `ml-alerts/config.yaml`, re-run `ml_train_deploy`. |
| Validate a shorter period | Run `etl_validate` with the job parameter `window_minutes`, e.g. `--params window_minutes=15`. |
| Change alert bucketing, cooldown, or priorities | Edit `alerting` in `etl/config.yaml`, redeploy `etl`, restart the pipeline. |
| Use a different LLM, or change the prompt or the narrative length | Edit `llm` or `narrative` in `narrative-generation/config.yaml` (the prompt text is in `src/etf_narratives/prompt.py`), re-run `narrative_deploy`. The stream keeps running. |
| Narrate only some alerts | Edit `narratives.priorities` (and `narratives.events`) in `etl/config.yaml`, redeploy `etl`, restart the pipeline. The default narrates every alert. |
| Turn narratives off | Set `narratives.enabled: false` in `etl/config.yaml`, redeploy `etl`, restart the pipeline. |
| Start from a clean state | Stop the pipeline, run `etl_reset` with the job parameter `confirm=RESET`, start the pipeline. |
| Stop spending | Stop the `etf_alerting` pipeline. In `dev` both endpoints scale to zero when idle; in other targets they stay up until deleted. |

## Use your own data

1. In `etl/config.yaml`, set `source.type` to `kafka` or `delta` and fill in that block. Messages are JSON; the canonical fields are `event_id`, `etf_id`, `venue`, `msg_type`, `bid`, `ask`, `bid_size`, `ask_size`, `event_time`.
2. If your field names differ, map them under `source.field_mapping` (`canonical_field: your_field`).
3. Each record needs an offset that increases within its partition. Kafka provides one. A Delta source must expose `value`, `partition`, `offset`, `timestamp` columns.
4. Adjust the validation rules in `etl/src/etf_etl/schema.py` if your feed has different requirements.
5. In `ml-alerts/config.yaml`, set `training.labels_table` to `null` unless you have labelled incident windows; the model trains without labels.
6. If you add features, describe them under `narrative.feature_descriptions` in `narrative-generation/config.yaml`. A feature without a description is named as is in narratives.

The Kafka and Delta readers have not been run against a live source; only the simulator source has been tested end to end.

## Tests

Each directory has unit and contract tests that need no workspace:

```bash
cd rule-based-alerts && uv run pytest
cd ../etl && uv run pytest
cd ../ml-alerts && uv run pytest
cd ../narrative-generation && uv run pytest
```

No test calls an LLM; the narrative tests replace it with a stub.

`etl_validate` is the end-to-end check against a running deployment. It verifies the endpoint contracts, source-to-alert latency, detection of injected anomalies, explanations on model alerts, parity between the rules endpoint and its in-process fallback, and that the features served to the endpoints equal the features published for training. For narratives it checks that the endpoint answers for a real alert, that eligible alerts have a narrative and that narratives are coming from the LLM, and how long a narrative takes after its alert.

## Things to know

- **The ±2σ rule is noisy by design.** About 5% of ordinary quotes fall outside a ±2σ band, so nearly every ETF and venue raises a priority-3 alert in most five-minute buckets. Priority separates the cases: priority 1 needs |z| ≥ 4. Raise `sigma_threshold` or change `alerting.priority_by_abs_z` to taste.
- **Warm-up.** An ETF and venue is not scored until it has `features.min_observations` quotes. For a few minutes after a cold start the rolling statistics are still settling and low-priority rule alerts are more frequent than in steady state.
- **Endpoint version swaps.** Rolling an endpoint to a new model version does not stop the stream, but at cutover the endpoint can answer 404 for a few seconds. In testing that lasted about ten seconds. During that time rule scoring falls back to the registered model in-process, and model scoring is skipped with `model_unavailable = true` on any alert. `etf_log.batch_log.error` records each failure.
- **Model features.** The anomaly model uses five of the nine published features by default. Adding the others (quote gap, size imbalance, raw spread, raw return) lowered precision from about 1.0 to about 0.6 on simulated data, because their harmless extremes look like anomalies to an unsupervised model.
- **Restarts.** After downtime the source replays what it missed, so alerts raised from that backlog carry correspondingly old source timestamps. Rows the pipeline has already processed are skipped by offset, so alerts are not raised twice.
- **Ownership in Lakebase.** The Lakebase schemas and tables are owned by the identity that first creates them (`etl_setup` or the pipeline). Run both as the same identity, or grant access yourself.
- **Development target of `etl`.** It does not use `mode: development`, because that mode forces continuous pipelines to be paused. It sets the equivalent presets (name prefix, development pipeline) explicitly.
- **Narratives follow alerts; they never hold them up.** An alert is committed first and narrated afterwards, usually within a few seconds. An alert without a row in `etf_log.alert_narratives` is waiting for its narrative, was excluded by `narratives.priorities` or `narratives.events`, or is older than `narratives.max_age_minutes`.
- **Every narrated alert goes to the LLM.** If the LLM call fails, or the reply is cut off, too long, or contains a number that is not in the alert, the stored narrative is a plain listing of the alert's facts instead. Those rows have `narrative_source = 'template'` and the reason in `error`.
- **Narrative volume.** Every alert is narrated by default, including the many low-priority ±2σ rule alerts. Each narrative is one LLM call of roughly 750 input and 140 output tokens. `narratives.priorities` limits narratives to the priorities you list.
- **Narrative endpoint version swaps.** Re-running `narrative_deploy` rolls the endpoint to a new version without stopping the stream. In testing the endpoint answered 404 on and off for about three minutes around the cutover; each failed request was repeated a second later, no narrative waited more than 4 seconds, and none was lost. Alerts themselves are unaffected.
- **The LLM is fixed at deployment.** The narrative model declares its LLM endpoint when it is registered, and Model Serving gives the served model credentials for that endpoint only. Changing `llm.endpoint_name` takes effect when `narrative_deploy` runs again. The identity that runs `narrative_deploy` needs permission to query the LLM endpoint.
- **Restarting after a long stop.** The simulator source replays the whole gap in a single micro-batch, which for a stop of hours is millions of quotes. Start clean instead: run `etl_reset` with `confirm=RESET`, then start the pipeline with a full refresh (`databricks pipelines start-update <pipeline-id> --full-refresh`). A full refresh empties the bronze, silver, and dead-letter tables.
