"""Register the rules model and create or update its serving endpoint.

Entry point of the `rules_deploy` job:

    rules_deploy --config <path to config.yaml> --env <environment>

Steps: log the model with thresholds from config.yaml, register it in Unity
Catalog, validate it with a prediction, move the alias, roll the endpoint to the
new version, and wait until the endpoint serves it.
"""

from __future__ import annotations

import argparse
import os
import time

import mlflow
import numpy as np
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

import etf_rule_alerts
from etf_rule_alerts.config import Config, load_config
from etf_rule_alerts.model import VERSION_ENV_VAR, build_signature
from etf_rule_alerts.rules import OUTPUT_COLUMNS


def example_input() -> pd.DataFrame:
    """Two quotes: the first breaches the 2σ band on the bid, the second does not."""
    return pd.DataFrame({
        "event_id": ["example-breach", "example-normal"],
        "etf_id": ["ETF001", "ETF001"],
        "venue": ["XNAS", "XNAS"],
        "bid": [101.00, 100.01],
        "ask": [101.05, 100.03],
        "bid_mean": [100.00, 100.00],
        "bid_std": [0.05, 0.05],
        "ask_mean": [100.02, 100.02],
        "ask_std": [0.05, 0.05],
        "n_obs": np.array([500, 500], dtype="int64"),
    })


def log_model(cfg: Config, registered_model_name: str | None = None):
    """Log the pyfunc model. Thresholds are baked in from the config."""
    package_dir = os.path.dirname(os.path.abspath(etf_rule_alerts.__file__))
    band = cfg.rules.price_band
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=os.path.join(package_dir, "model.py"),
        code_paths=[package_dir],
        model_config={"sigma_threshold": band.sigma_threshold, "sides": list(band.sides)},
        signature=build_signature(band.sigma_threshold),
        input_example=example_input(),
        pip_requirements=[
            f"mlflow=={mlflow.__version__}",
            f"pandas=={pd.__version__}",
            f"numpy=={np.__version__}",
        ],
        registered_model_name=registered_model_name,
    )


def validate_model(model_uri: str) -> pd.DataFrame:
    """Load the logged model and check its output against the contract."""
    model = mlflow.pyfunc.load_model(model_uri)
    result = model.predict(example_input())
    missing = [c for c in [*OUTPUT_COLUMNS, "rules_version"] if c not in result.columns]
    if missing:
        raise RuntimeError(f"model output is missing columns: {missing}")
    if list(result["alert"]) != [True, False]:
        raise RuntimeError(f"unexpected alerts for the example input: {list(result['alert'])}")
    return result


# --------------------------------------------------------------------------
# Unity Catalog and serving endpoint helpers. These are repeated in ml-alerts
# so that each directory can be used on its own.
# --------------------------------------------------------------------------

def ensure_schema(w: WorkspaceClient, catalog: str, schema: str) -> None:
    try:
        w.schemas.get(full_name=f"{catalog}.{schema}")
    except NotFound:
        w.schemas.create(name=schema, catalog_name=catalog)
        print(f"created schema {catalog}.{schema}")


def set_experiment(w: WorkspaceClient, experiment_path: str) -> str:
    path = experiment_path.replace("{user}", w.current_user.me().user_name)
    w.workspace.mkdirs(os.path.dirname(path))
    mlflow.set_experiment(path)
    return path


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


def smoke_test(w: WorkspaceClient, endpoint_name: str, expected_version: str) -> None:
    """Query the live endpoint with the example input."""
    records = example_input().to_dict(orient="records")
    response = query_endpoint(w, endpoint_name, records)
    predictions = response.predictions
    alerts = [row["alert"] for row in predictions]
    versions = {row["rules_version"] for row in predictions}
    if alerts != [True, False]:
        raise RuntimeError(f"endpoint returned unexpected alerts: {alerts}")
    if versions != {expected_version}:
        raise RuntimeError(f"endpoint reports versions {versions}, expected {expected_version}")
    print(f"smoke test passed: {predictions[0]['reason_codes']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--env", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    w = WorkspaceClient()
    model_full_name = cfg.model_full_name

    ensure_schema(w, cfg.catalog, cfg.schema_)
    mlflow.set_registry_uri("databricks-uc")
    experiment = set_experiment(w, cfg.experiment_path)
    print(f"experiment: {experiment}")

    with mlflow.start_run(run_name="rules_deploy"):
        mlflow.log_params({
            "sigma_threshold": cfg.rules.price_band.sigma_threshold,
            "sides": ",".join(cfg.rules.price_band.sides),
        })
        info = log_model(cfg, registered_model_name=model_full_name)
    version = str(info.registered_model_version)
    print(f"registered {model_full_name} version {version}")

    validate_model(info.model_uri)
    MlflowClient(registry_uri="databricks-uc").set_registered_model_alias(
        model_full_name, cfg.model_alias, version
    )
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
    smoke_test(w, cfg.endpoint_name, expected_version=f"{model_full_name}/{version}")


if __name__ == "__main__":
    main()
