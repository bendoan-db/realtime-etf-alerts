"""Contract tests: log the pyfunc model to a local MLflow store and load it back."""

import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from etf_rule_alerts.config import load_config
from etf_rule_alerts.deploy import example_input, log_model, validate_model
from etf_rule_alerts.model import VERSION_ENV_VAR

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def model_uri(tmp_path_factory):
    store = tmp_path_factory.mktemp("mlruns")
    mlflow.set_tracking_uri(f"sqlite:///{store}/mlflow.db")
    mlflow.set_experiment("rules-model-test")
    cfg = load_config(str(CONFIG_PATH), "dev")
    with mlflow.start_run():
        info = log_model(cfg)
    return info.model_uri


def test_logged_model_passes_validation(model_uri):
    result = validate_model(model_uri)
    assert list(result["alert"]) == [True, False]
    assert result.loc[0, "breaches"] == ["BID_ABOVE", "ASK_ABOVE"]


def test_version_comes_from_the_serving_environment(model_uri, monkeypatch):
    monkeypatch.setenv(VERSION_ENV_VAR, "cat.sch.etf_rules_model/7")
    result = mlflow.pyfunc.load_model(model_uri).predict(example_input())
    assert set(result["rules_version"]) == {"cat.sch.etf_rules_model/7"}


def test_threshold_can_be_overridden_per_request(model_uri):
    model = mlflow.pyfunc.load_model(model_uri)
    strict = model.predict(example_input(), params={"sigma_threshold": 50.0})
    assert not strict["alert"].any()


def test_extra_columns_in_the_request_are_ignored(model_uri):
    frame = example_input()
    frame["spread_bps"] = 2.5
    frame["anything_else"] = "x"
    result = mlflow.pyfunc.load_model(model_uri).predict(frame)
    assert list(result["alert"]) == [True, False]


def test_price_columns_must_be_floating_point(model_uri):
    """MLflow does not widen int64 to double, so callers must send float columns."""
    model = mlflow.pyfunc.load_model(model_uri)
    frame = example_input()
    frame["bid"] = [101.0, 100.0]
    assert list(model.predict(frame)["alert"]) == [True, False]
    frame["bid"] = [101, 100]
    with pytest.raises(mlflow.exceptions.MlflowException, match="bid"):
        model.predict(frame)


def test_contract_fixture(model_uri):
    """The request/response example that the etl client is tested against."""
    request = json.loads((FIXTURES / "rules_request.json").read_text())
    expected = json.loads((FIXTURES / "rules_response.json").read_text())
    split = request["dataframe_split"]
    frame = pd.DataFrame(split["data"], columns=split["columns"])
    result = mlflow.pyfunc.load_model(model_uri).predict(frame)
    actual = json.loads(result.to_json(orient="records"))
    assert [set(row) for row in actual] == [set(row) for row in expected["predictions"]]
    for got, want in zip(actual, expected["predictions"]):
        assert got["event_id"] == want["event_id"]
        assert got["alert"] == want["alert"]
        assert got["breaches"] == want["breaches"]
        assert got["max_abs_z"] == pytest.approx(want["max_abs_z"], rel=1e-6)
