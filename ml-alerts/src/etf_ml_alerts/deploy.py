"""Validate a registered anomaly model and create or update its serving endpoint.

Entry point of the `deploy` task of the `ml_train_deploy` job:

    ml_deploy --config <path to config.yaml> --env <environment> [--version N]

Without `--version` it deploys the newest registered version. Steps: validate
the model with a prediction, move the alias, roll the endpoint to the version,
and wait until the endpoint serves it.
"""

from __future__ import annotations

import argparse
import math
import time

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, NotFound
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    EndpointStateConfigUpdate,
    EndpointStateReady,
    ServedEntityInput,
)
from mlflow.tracking import MlflowClient

from etf_ml_alerts.config import load_config
from etf_ml_alerts.model import OUTPUT_COLUMNS, VERSION_ENV_VAR


def newest_version(client: MlflowClient, model_full_name: str) -> str:
    versions = [int(v.version) for v in client.search_model_versions(f"name='{model_full_name}'")]
    if not versions:
        raise SystemExit(f"{model_full_name} has no registered versions; run the train task first")
    return str(max(versions))


def check_output(result: pd.DataFrame, n_rows: int, n_features: int) -> None:
    """Raise if a prediction result does not honor the output contract."""
    missing = [c for c in OUTPUT_COLUMNS if c not in result.columns]
    if missing:
        raise RuntimeError(f"model output is missing columns: {missing}")
    if len(result) != n_rows:
        raise RuntimeError(f"model returned {len(result)} rows for {n_rows} inputs")
    for row in result.to_dict("records"):
        if not 0 < row["anomaly_score"] <= 1:
            raise RuntimeError(f"anomaly_score out of range: {row['anomaly_score']}")
        explained = row["shap_values"] is not None
        if row["is_anomaly"] and not explained:
            raise RuntimeError(f"flagged row {row['event_id']} has no SHAP values")
        if explained and not (len(row["shap_values"]) == len(row["shap_feature_names"]) == n_features):
            raise RuntimeError(f"row {row['event_id']}: SHAP values do not match the feature list")
        if explained and not all(math.isfinite(v) for v in row["shap_values"]):
            raise RuntimeError(f"row {row['event_id']}: non-finite SHAP values")


def validate_model(model_uri: str) -> pd.DataFrame:
    """Load the registered model and run it on its own input example."""
    model = mlflow.pyfunc.load_model(model_uri)
    example = model.input_example
    result = model.predict(example)
    check_output(result, n_rows=len(example), n_features=len(example.columns) - 1)
    if not result["is_anomaly"].any():
        raise RuntimeError("the input example contains the most anomalous training rows, but none was flagged")
    return example


# --------------------------------------------------------------------------
# Serving endpoint helper. Repeated from rule-based-alerts so that each
# directory can be used on its own.
# --------------------------------------------------------------------------

def deploy_endpoint(
    w: WorkspaceClient,
    endpoint_name: str,
    model_full_name: str,
    version: str,
    workload_size: str,
    scale_to_zero: bool,
    timeout_minutes: int,
) -> None:
    """Create the endpoint, or roll it to `version`, and wait until it serves that version."""
    served = ServedEntityInput(
        entity_name=model_full_name,
        entity_version=str(version),
        workload_size=workload_size,
        scale_to_zero_enabled=scale_to_zero,
        environment_vars={VERSION_ENV_VAR: f"{model_full_name}/{version}"},
    )
    try:
        current = w.serving_endpoints.get(endpoint_name)
    except NotFound:
        current = None

    if current is None:
        print(f"creating endpoint {endpoint_name} with version {version}")
        w.serving_endpoints.create(
            name=endpoint_name,
            config=EndpointCoreConfigInput(name=endpoint_name, served_entities=[served]),
        )
    elif _already_serving(current, served):
        # Re-issuing an identical configuration would put the endpoint through another rollout.
        print(f"endpoint {endpoint_name} already serves version {version}; nothing to update")
    else:
        print(f"updating endpoint {endpoint_name} to version {version}")
        w.serving_endpoints.update_config(name=endpoint_name, served_entities=[served])

    deadline = time.time() + timeout_minutes * 60
    while True:
        endpoint = w.serving_endpoints.get(endpoint_name)
        state = endpoint.state
        if state.config_update == EndpointStateConfigUpdate.UPDATE_FAILED:
            raise RuntimeError(f"endpoint {endpoint_name} update failed; check its build logs")
        active = (endpoint.config.served_entities or []) if endpoint.config else []
        serving_target = any(str(e.entity_version) == str(version) for e in active)
        if (
            state.ready == EndpointStateReady.READY
            and state.config_update == EndpointStateConfigUpdate.NOT_UPDATING
            and serving_target
        ):
            print(f"endpoint {endpoint_name} is ready and serving version {version}")
            return
        if time.time() > deadline:
            raise TimeoutError(f"endpoint {endpoint_name} not ready after {timeout_minutes} minutes")
        print(f"waiting for {endpoint_name}: ready={state.ready}, config_update={state.config_update}")
        time.sleep(30)


def _already_serving(endpoint, served: ServedEntityInput) -> bool:
    """True if the endpoint is settled on exactly the configuration we would send."""
    if endpoint.state.config_update != EndpointStateConfigUpdate.NOT_UPDATING or not endpoint.config:
        return False
    active = endpoint.config.served_entities or []
    return len(active) == 1 and (
        active[0].entity_name == served.entity_name
        and str(active[0].entity_version) == str(served.entity_version)
        and active[0].workload_size == served.workload_size
        and bool(active[0].scale_to_zero_enabled) == bool(served.scale_to_zero_enabled)
        and (active[0].environment_vars or {}) == (served.environment_vars or {})
    )


def query_endpoint(w: WorkspaceClient, endpoint_name: str, records: list[dict], attempts: int = 12):
    """Query the endpoint, retrying while a freshly updated endpoint becomes routable.

    An endpoint can report ready a little before queries reach it.
    """
    for attempt in range(1, attempts + 1):
        try:
            return w.serving_endpoints.query(name=endpoint_name, dataframe_records=records)
        except DatabricksError as error:
            if attempt == attempts:
                raise
            print(f"query attempt {attempt} failed ({error}); retrying in 10 seconds")
            time.sleep(10)


def smoke_test(w: WorkspaceClient, endpoint_name: str, example: pd.DataFrame, expected_version: str) -> None:
    """Query the live endpoint with the model's input example."""
    response = query_endpoint(w, endpoint_name, example.to_dict(orient="records"))
    result = pd.DataFrame(response.predictions)
    check_output(result, n_rows=len(example), n_features=len(example.columns) - 1)
    versions = set(result["model_version"])
    if versions != {expected_version}:
        raise RuntimeError(f"endpoint reports versions {versions}, expected {expected_version}")
    flagged = result[result["is_anomaly"]]
    print(f"smoke test passed: {len(flagged)} of {len(result)} example rows flagged; "
          f"first explanation: {list(flagged['reason_codes'])[:1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--env", required=True)
    parser.add_argument("--version", default=None, help="model version to deploy (default: newest)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    w = WorkspaceClient()
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient(registry_uri="databricks-uc")
    model_full_name = cfg.model_full_name
    version = args.version or newest_version(client, model_full_name)

    example = validate_model(f"models:/{model_full_name}/{version}")
    print(f"validated {model_full_name} version {version}")
    client.set_registered_model_alias(model_full_name, cfg.model_alias, version)
    print(f"alias '{cfg.model_alias}' -> version {version}")

    deploy_endpoint(
        w,
        endpoint_name=cfg.endpoint_name,
        model_full_name=model_full_name,
        version=version,
        workload_size=cfg.serving.workload_size,
        scale_to_zero=cfg.serving.scale_to_zero,
        timeout_minutes=cfg.serving.ready_timeout_minutes,
    )
    smoke_test(w, cfg.endpoint_name, example, expected_version=f"{model_full_name}/{version}")


if __name__ == "__main__":
    main()
