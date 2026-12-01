"""Register the narrative model and create or update its serving endpoint.

Entry point of the `narrative_deploy` job:

    narrative_deploy --config <path to config.yaml> --env <environment>

Steps: log the model with the prompt and LLM settings from config.yaml, register
it in Unity Catalog, validate it with a prediction, move the alias, roll the
endpoint to the new version, and query the endpoint.

The LLM endpoint is declared as a resource of the model version. Model Serving
uses that declaration to give the served model credentials for the LLM, so a
change to `llm.endpoint_name` takes effect only through this job.
"""

from __future__ import annotations

import argparse
import os
import time

import mlflow
import pandas as pd
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    EndpointStateConfigUpdate,
    EndpointStateReady,
    ServedEntityInput,
)
from databricks.sdk.version import __version__ as SDK_VERSION
from mlflow.models.resources import DatabricksServingEndpoint
from mlflow.tracking import MlflowClient

import etf_narratives
from etf_narratives.config import Config, load_config
from etf_narratives.examples import example_input
from etf_narratives.generate import OUTPUT_COLUMNS, SOURCE_LLM, SOURCE_TEMPLATE
from etf_narratives.model import VERSION_ENV_VAR, build_signature


def log_model(cfg: Config, registered_model_name: str | None = None):
    """Log the pyfunc model. The prompt and the LLM settings are baked in from the config."""
    package_dir = os.path.dirname(os.path.abspath(etf_narratives.__file__))
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=os.path.join(package_dir, "model.py"),
        code_paths=[package_dir],
        model_config=cfg.model_settings(),
        signature=build_signature(),
        input_example=example_input(),
        pip_requirements=[
            f"mlflow=={mlflow.__version__}",
            f"pandas=={pd.__version__}",
            f"requests=={requests.__version__}",
            f"databricks-sdk=={SDK_VERSION}",
        ],
        # Model Serving gives the served model credentials for this endpoint.
        resources=[DatabricksServingEndpoint(endpoint_name=cfg.llm.endpoint_name)],
        registered_model_name=registered_model_name,
    )


def check_output(result: pd.DataFrame, n_rows: int) -> None:
    """Raise if a prediction result does not honor the output contract, or the LLM was never reached."""
    missing = [c for c in OUTPUT_COLUMNS if c not in result.columns]
    if missing:
        raise RuntimeError(f"model output is missing columns: {missing}")
    if len(result) != n_rows:
        raise RuntimeError(f"model returned {len(result)} rows for {n_rows} inputs")
    rows = result.to_dict("records")
    for row in rows:
        if not row["narrative"] or not isinstance(row["narrative"], str):
            raise RuntimeError(f"row {row['event_id']} has no narrative: {row['error']}")
        if row["narrative_source"] not in (SOURCE_LLM, SOURCE_TEMPLATE):
            raise RuntimeError(f"row {row['event_id']} has an unknown source: {row['narrative_source']}")
    if not any(row["narrative_source"] == SOURCE_LLM for row in rows):
        errors = sorted({str(row["error"]) for row in rows})
        raise RuntimeError(f"no example narrative came from the LLM; every row fell back to the template: {errors}")


def validate_model(model_uri: str) -> pd.DataFrame:
    """Load the logged model and narrate the example alerts with the configured LLM."""
    result = mlflow.pyfunc.load_model(model_uri).predict(example_input())
    check_output(result, n_rows=len(example_input()))
    return result


# --------------------------------------------------------------------------
# Unity Catalog and serving endpoint helpers. These are repeated from the
# other directories so that each directory can be used on its own.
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

    An endpoint can report ready a little before queries reach it: for a short
    while they can be refused or left waiting.
    """
    for attempt in range(1, attempts + 1):
        try:
            return w.serving_endpoints.query(name=endpoint_name, dataframe_records=records)
        except Exception as error:      # not found, not ready, or timed out while the rollout settles
            if attempt == attempts:
                raise
            print(f"query attempt {attempt} failed ({type(error).__name__}: {error}); retrying in 10 seconds")
            time.sleep(10)


def smoke_test(w: WorkspaceClient, endpoint_name: str, expected_version: str, attempts: int = 18) -> None:
    """Query the live endpoint with the example alerts until the expected version answers.

    For some seconds after a rollout reports ready, the previous version can
    still answer. Failing on that would make the job retry, register another
    version, and roll the endpoint a second time, so keep asking instead.

    This is also the check that the served model can reach the LLM with the
    credentials Model Serving gave it: if it cannot, every row comes back from
    the template and the check fails with the reason.
    """
    example = example_input()
    for attempt in range(1, attempts + 1):
        response = query_endpoint(w, endpoint_name, example.to_dict(orient="records"))
        result = pd.DataFrame(response.predictions)
        versions = set(result["narrative_version"]) if "narrative_version" in result else set()
        if versions == {expected_version}:
            break
        if attempt == attempts:
            raise RuntimeError(f"endpoint reports versions {versions}, expected {expected_version}")
        print(f"endpoint still answers as {sorted(versions)}; asking again in 10 seconds")
        time.sleep(10)
    check_output(result, n_rows=len(example))
    from_llm = result[result["narrative_source"] == SOURCE_LLM]
    print(f"smoke test passed: {len(from_llm)} of {len(result)} example narratives came from the LLM")
    print(f"example narrative: {from_llm.iloc[0]['narrative']}")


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

    with mlflow.start_run(run_name="narrative_deploy"):
        mlflow.log_params({
            "llm_endpoint": cfg.llm.endpoint_name,
            "llm_request": str(cfg.llm.request),
            "max_words": cfg.narrative.max_words,
            "require_grounded_numbers": cfg.narrative.require_grounded_numbers,
        })
        info = log_model(cfg, registered_model_name=model_full_name)
    version = str(info.registered_model_version)
    print(f"registered {model_full_name} version {version}; LLM endpoint {cfg.llm.endpoint_name}")

    validated = validate_model(info.model_uri)
    print(f"validated: {list(validated['narrative_source'])}")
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
