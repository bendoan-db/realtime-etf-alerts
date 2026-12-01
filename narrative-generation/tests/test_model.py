"""Contract tests: log the pyfunc model to a local MLflow store and load it back.

The LLM is replaced at the HTTP layer, so the logged model runs its real code
path (facts, prompt, request, checks) without calling anything.
"""

import json

import databricks.sdk
import mlflow
import pandas as pd
import pytest
import requests

from etf_narratives import llm
from etf_narratives.config import load_config
from etf_narratives.deploy import check_output, log_model, validate_model
from etf_narratives.examples import example_input
from etf_narratives.generate import OUTPUT_COLUMNS
from etf_narratives.model import VERSION_ENV_VAR
from helpers import CONFIG_PATH, FIXTURES, FakeResponse, chat_body, restate


class FakeLlmEndpoint:
    """Answers chat requests the way the LLM serving endpoint does."""

    def __init__(self):
        self.requests: list[dict] = []
        self.status = 200

    def post(self, session, url, json=None, headers=None, timeout=None, **kwargs):
        self.requests.append({"url": url, "json": json, "timeout": timeout})
        if self.status != 200:
            return FakeResponse(status_code=self.status, body={"message": "unavailable"})
        return FakeResponse(body=chat_body(restate(json["messages"])))


class FakeWorkspaceClient:
    class config:
        host = "https://example.cloud.databricks.com"

        @staticmethod
        def authenticate():
            return {"Authorization": "Bearer t"}


@pytest.fixture(scope="module")
def endpoint():
    fake, patch = FakeLlmEndpoint(), pytest.MonkeyPatch()
    patch.setattr(requests.Session, "post", lambda session, url, **kwargs: fake.post(session, url, **kwargs))
    patch.setattr(databricks.sdk, "WorkspaceClient", FakeWorkspaceClient)
    patch.setattr(llm, "_connection", None)
    yield fake
    patch.undo()


@pytest.fixture(autouse=True)
def reset(endpoint):
    endpoint.requests.clear()
    endpoint.status = 200


@pytest.fixture(scope="module")
def model_uri(tmp_path_factory, endpoint):
    store = tmp_path_factory.mktemp("mlruns")
    mlflow.set_tracking_uri(f"sqlite:///{store}/mlflow.db")
    mlflow.set_experiment("narrative-model-test")
    cfg = load_config(str(CONFIG_PATH), "dev")
    with mlflow.start_run():
        info = log_model(cfg)
    return info.model_uri


def test_logged_model_passes_validation(model_uri, endpoint):
    result = validate_model(model_uri)
    assert list(result.columns) == OUTPUT_COLUMNS
    assert list(result["narrative_source"]) == ["llm", "llm"] and result["error"].isna().all()
    assert "ETF020 on venue XNAS" in result.loc[0, "narrative"]


def test_the_model_sends_what_config_yaml_says(model_uri, endpoint):
    mlflow.pyfunc.load_model(model_uri).predict(example_input())
    assert len(endpoint.requests) == 2                                 # one LLM call per alert
    request = endpoint.requests[0]
    assert request["url"].endswith("/serving-endpoints/databricks-claude-sonnet-5-5/invocations")
    assert request["json"]["max_tokens"] == 4000 and request["json"]["output_config"] == {"effort": "low"}
    assert "temperature" not in request["json"]
    assert request["timeout"] == 20
    assert "70 words or fewer" in request["json"]["messages"][0]["content"]


def test_the_llm_endpoint_is_declared_as_a_resource_of_the_model(model_uri):
    """Model Serving issues the served model credentials for the endpoints declared here."""
    resources = mlflow.models.Model.load(model_uri).resources
    assert resources["databricks"]["serving_endpoint"] == [{"name": "databricks-claude-sonnet-5-5"}]


def test_version_comes_from_the_serving_environment(model_uri, monkeypatch):
    monkeypatch.setenv(VERSION_ENV_VAR, "cat.sch.etf_narrative_model/7")
    result = mlflow.pyfunc.load_model(model_uri).predict(example_input())
    assert set(result["narrative_version"]) == {"cat.sch.etf_narrative_model/7"}


def test_a_failing_llm_gives_template_narratives(model_uri, endpoint):
    endpoint.status = 503
    result = mlflow.pyfunc.load_model(model_uri).predict(example_input())
    assert list(result["narrative_source"]) == ["template", "template"]
    assert all(error.startswith("llm_http_503") for error in result["error"])
    assert result.loc[0, "narrative"].startswith("Alert: MODEL_ANOMALY, priority 2")
    with pytest.raises(RuntimeError, match="no example narrative came from the LLM"):
        check_output(result, n_rows=2)                                 # deployment stops here


def test_no_request_parameter_routes_an_alert_around_the_llm(model_uri, endpoint):
    model = mlflow.pyfunc.load_model(model_uri)
    result = model.predict(example_input(), params={"use_llm": False})
    assert len(endpoint.requests) == 2 and set(result["narrative_source"]) == {"llm"}


def test_extra_columns_in_the_request_are_ignored(model_uri):
    frame = example_input()
    frame["priority"] = 1
    result = mlflow.pyfunc.load_model(model_uri).predict(frame)
    assert list(result["event_id"]) == list(frame["event_id"])


def test_contract_fixture(model_uri, endpoint):
    """The request the etl dispatcher sends, built by etl's own payload builder, and the response it reads."""
    request = json.loads((FIXTURES / "narrative_request.json").read_text())["dataframe_split"]
    expected = json.loads((FIXTURES / "narrative_response.json").read_text())["predictions"]
    frame = pd.DataFrame(request["data"], columns=request["columns"])
    result = mlflow.pyfunc.load_model(model_uri).predict(frame)
    actual = json.loads(result.to_json(orient="records"))
    assert [set(row) for row in actual] == [set(row) for row in expected]
    assert [row["event_id"] for row in actual] == [row["event_id"] for row in expected]
    assert all(row["narrative"] and row["narrative_source"] == "llm" for row in actual)
    # The escalation event is described as one, from the payload etl wrote.
    assert "escalated to priority 1" in endpoint.requests[0]["json"]["messages"][1]["content"]
