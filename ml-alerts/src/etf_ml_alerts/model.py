"""MLflow pyfunc wrapper for the anomaly model: score, alert, and explain.

Logged with the "models from code" pattern: MLflow stores this file and runs it
when the model is loaded. The fitted estimator and its metadata (feature list,
alert threshold, explanation settings) are artifacts.

Scores are `-score_samples(x)`, in (0, 1]; higher is more anomalous. SHAP values
are computed only for the rows that need them and are sign-normalized so that a
positive value pushes a quote toward "anomalous".
"""

from __future__ import annotations

import json
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from mlflow.models import ModelSignature
from mlflow.pyfunc import PythonModel
from mlflow.types import ColSpec, DataType, ParamSchema, ParamSpec, Schema
from mlflow.types.schema import Array

# Set on the served entity by the deploy step, so every response carries the
# Unity Catalog version that produced it.
VERSION_ENV_VAR = "ETF_ALERTS_MODEL_VERSION"

OUTPUT_COLUMNS = [
    "event_id", "is_anomaly", "anomaly_score", "threshold",
    "shap_feature_names", "shap_values", "shap_base_value", "reason_codes", "model_version",
]


def anomaly_scores(estimator, features: np.ndarray) -> np.ndarray:
    """Anomaly score in (0, 1]; higher is more anomalous."""
    return -estimator.score_samples(features)


def shap_direction(explainer, estimator, sample: np.ndarray) -> float:
    """+1 or -1: the factor that makes positive SHAP values mean "more anomalous".

    The tree explainer explains the forest's raw output, whose direction is an
    implementation detail of the library, so it is measured instead of assumed.
    """
    totals = np.asarray(explainer.shap_values(sample)).sum(axis=1)
    correlation = np.corrcoef(totals, anomaly_scores(estimator, sample))[0, 1]
    return 1.0 if correlation >= 0 else -1.0


def build_signature(features: list[str], explain_mode: str, top_k: int) -> ModelSignature:
    inputs = Schema([ColSpec(DataType.string, "event_id"), *[ColSpec(DataType.double, name) for name in features]])
    outputs = Schema([
        ColSpec(DataType.string, "event_id"),
        ColSpec(DataType.boolean, "is_anomaly"),
        ColSpec(DataType.double, "anomaly_score"),
        ColSpec(DataType.double, "threshold"),
        ColSpec(Array(DataType.string), "shap_feature_names", required=False),
        ColSpec(Array(DataType.double), "shap_values", required=False),
        ColSpec(DataType.double, "shap_base_value", required=False),
        ColSpec(Array(DataType.string), "reason_codes"),
        ColSpec(DataType.string, "model_version"),
    ])
    params = ParamSchema([
        ParamSpec("explain", DataType.string, explain_mode),
        ParamSpec("top_k", DataType.long, int(top_k)),
    ])
    return ModelSignature(inputs=inputs, outputs=outputs, params=params)


class AnomalyModel(PythonModel):
    def load_context(self, context):
        self.estimator = joblib.load(context.artifacts["estimator"])
        with open(context.artifacts["metadata"]) as handle:
            metadata = json.load(handle)
        self.features: list[str] = metadata["features"]
        self.threshold = float(metadata["threshold"])
        self.shap_sign = float(metadata["shap_sign"])
        self.explain_mode: str = metadata["explain"]["mode"]
        self.top_k = int(metadata["explain"]["top_k"])
        self.max_explained_rows = int(metadata["explain"]["max_rows"])
        self.explainer = shap.TreeExplainer(self.estimator)
        self.base_value = self.shap_sign * float(np.ravel(self.explainer.expected_value)[0])
        self.version = os.environ.get(VERSION_ENV_VAR, "unversioned")

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        params = params or {}
        mode = params.get("explain", self.explain_mode)
        top_k = int(params.get("top_k", self.top_k))

        values = model_input[self.features].to_numpy("float64")
        scores = anomaly_scores(self.estimator, values) if len(values) else np.empty(0)
        flagged = scores >= self.threshold

        n = len(values)
        names: list = [None] * n
        contributions: list = [None] * n
        base_values: list = [None] * n
        reasons: list = [[] for _ in range(n)]

        if mode == "all":
            candidates = np.arange(n)
        elif mode == "flagged":
            candidates = np.flatnonzero(flagged)
        else:
            candidates = np.empty(0, dtype=int)
        # Explanations cost about a millisecond a row; cap them at the highest-scoring rows.
        if len(candidates) > self.max_explained_rows:
            candidates = candidates[np.argsort(-scores[candidates])[: self.max_explained_rows]]

        if len(candidates):
            shap_values = self.shap_sign * np.asarray(self.explainer.shap_values(values[candidates]))
            for row, contribution in zip(candidates.tolist(), shap_values):
                names[row] = list(self.features)
                contributions[row] = [float(c) for c in contribution]
                base_values[row] = self.base_value
                strongest = [i for i in np.argsort(-contribution)[:top_k] if contribution[i] > 0]
                reasons[row] = [
                    f"{self.features[i]}={values[row, i]:.3g} ({contribution[i]:+.2f})" for i in strongest
                ]

        return pd.DataFrame({
            "event_id": model_input["event_id"].to_numpy(),
            "is_anomaly": [bool(f) for f in flagged],
            "anomaly_score": [float(s) for s in scores],
            "threshold": self.threshold,
            "shap_feature_names": names,
            "shap_values": contributions,
            # object dtype keeps "not explained" as null rather than NaN
            "shap_base_value": pd.Series(base_values, dtype="object"),
            "reason_codes": reasons,
            "model_version": self.version,
        }, columns=OUTPUT_COLUMNS)


mlflow.models.set_model(AnomalyModel())
