"""Contract tests: log the pyfunc model to a local MLflow store and load it back."""

import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from etf_ml_alerts.deploy import check_output, validate_model
from etf_ml_alerts.model import OUTPUT_COLUMNS, VERSION_ENV_VAR
from helpers import FIXTURES


@pytest.fixture(scope="module")
def model(model_uri):
    return mlflow.pyfunc.load_model(model_uri)


@pytest.fixture(scope="module")
def sample(cfg, data, trained):
    """Ten flagged quotes followed by ten ordinary ones."""
    frame = data[0]
    flagged = np.flatnonzero(trained.scores >= trained.threshold)[:10]
    ordinary = np.argsort(trained.scores)[:10]
    return frame.iloc[np.concatenate([flagged, ordinary])][["event_id", *cfg.model.features]].reset_index(drop=True)


def test_logged_model_passes_validation(model_uri):
    example = validate_model(model_uri)
    assert len(example) == 5


def test_output_contract(cfg, model, sample, trained):
    result = model.predict(sample)
    assert list(result.columns) == OUTPUT_COLUMNS
    assert list(result["event_id"]) == list(sample["event_id"])
    assert list(result["is_anomaly"]) == [True] * 10 + [False] * 10
    assert set(result["threshold"]) == {trained.threshold}
    check_output(result, n_rows=20, n_features=len(cfg.model.features))

    flagged, ordinary = result.iloc[0], result.iloc[15]
    assert flagged["shap_feature_names"] == cfg.model.features
    assert len(flagged["shap_values"]) == len(cfg.model.features)
    assert 1 <= len(flagged["reason_codes"]) <= cfg.model.explain.top_k
    assert ordinary["shap_values"] is None and ordinary["shap_feature_names"] is None
    assert ordinary["shap_base_value"] is None and ordinary["reason_codes"] == []
    json.loads(result.to_json(orient="records"))            # what the endpoint would serialize


def test_positive_shap_values_push_toward_anomalous(cfg, model, data, trained):
    """The feature that was made extreme carries the largest positive contribution."""
    frame, anomalies = data
    blowout = anomalies[anomalies["kind"] == "SPREAD_BLOWOUT"].iloc[0]
    rows = frame[(frame["etf_id"] == blowout["etf_id"]) & (frame["venue"] == blowout["venue"])
                 & (frame["event_time"] >= blowout["start_time"]) & (frame["event_time"] < blowout["end_time"])]
    result = model.predict(rows[["event_id", *cfg.model.features]], params={"explain": "all"})
    for row in result.to_dict("records"):
        contributions = dict(zip(row["shap_feature_names"], row["shap_values"]))
        assert max(contributions, key=contributions.get) == "spread_ratio"
        assert row["reason_codes"][0].startswith("spread_ratio=")
        assert "(+" in row["reason_codes"][0]

    # 80 rows: fewer than explain.max_rows, so every row is explained.
    everything = model.predict(frame[["event_id", *cfg.model.features]].iloc[::300], params={"explain": "all"})
    assert len(everything) < cfg.model.explain.max_rows
    totals = np.array([sum(values) for values in everything["shap_values"]])
    assert np.corrcoef(totals, everything["anomaly_score"])[0, 1] > 0.9


def test_explain_modes_and_top_k(model, sample):
    none = model.predict(sample, params={"explain": "none"})
    assert none["shap_values"].isna().all() and all(codes == [] for codes in none["reason_codes"])
    assert list(none["is_anomaly"]) == [True] * 10 + [False] * 10      # alerts do not depend on explanations

    everything = model.predict(sample, params={"explain": "all"})
    assert everything["shap_values"].notna().all()

    one = model.predict(sample, params={"top_k": 1})
    assert all(len(codes) == 1 for codes in one["reason_codes"][:10])


def test_explanations_are_capped_at_the_highest_scoring_rows(cfg, data, trained, tmp_path):
    from etf_ml_alerts.train import example_rows, log_model

    capped = cfg.model_copy(update={"model": cfg.model.model_copy(
        update={"explain": cfg.model.explain.model_copy(update={"max_rows": 3})}
    )})
    with mlflow.start_run():
        info = log_model(capped, trained, example_rows(data[0], trained))
    frame = data[0][["event_id", *cfg.model.features]].iloc[:3000]
    result = mlflow.pyfunc.load_model(info.model_uri).predict(frame, params={"explain": "all"})
    explained = result[result["shap_values"].notna()]
    assert len(explained) == 3
    assert set(explained["event_id"]) == set(result.nlargest(3, "anomaly_score")["event_id"])


def test_version_comes_from_the_serving_environment(model_uri, sample, monkeypatch):
    monkeypatch.setenv(VERSION_ENV_VAR, "cat.sch.etf_anomaly_model/9")
    result = mlflow.pyfunc.load_model(model_uri).predict(sample)
    assert set(result["model_version"]) == {"cat.sch.etf_anomaly_model/9"}


def test_empty_request(model, sample):
    result = model.predict(sample.iloc[0:0])
    assert list(result.columns) == OUTPUT_COLUMNS and len(result) == 0


def test_a_missing_feature_column_is_an_error(model, sample):
    with pytest.raises(mlflow.exceptions.MlflowException, match="spread_ratio"):
        model.predict(sample.drop(columns=["spread_ratio"]))


def test_contract_fixture(cfg, model):
    """The request the etl pipeline sends, and the response shape it reads."""
    request = json.loads((FIXTURES / "model_request.json").read_text())["dataframe_split"]
    expected = json.loads((FIXTURES / "model_response.json").read_text())["predictions"]
    assert set(cfg.model.features) <= set(request["columns"])       # etl produces every feature the model needs

    result = model.predict(pd.DataFrame(request["data"], columns=request["columns"]), params={"explain": "all"})
    actual = json.loads(result.to_json(orient="records"))
    assert [row["event_id"] for row in actual] == ["q-1", "q-2", "q-3"]
    for row in actual:
        assert set(row) == set(expected[0]) == set(OUTPUT_COLUMNS)
        assert row["shap_feature_names"] == expected[0]["shap_feature_names"]
        assert len(row["shap_values"]) == len(expected[0]["shap_values"])
