"""MLflow pyfunc wrapper for the price-band rule.

Logged with the "models from code" pattern: MLflow stores this file and runs it
when the model is loaded, so there is no pickled class to break across Python
versions. Thresholds come from `model_config`, which is filled from config.yaml
when the model is logged.
"""

from __future__ import annotations

import os

import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.pyfunc import PythonModel
from mlflow.types import ColSpec, DataType, ParamSchema, ParamSpec, Schema
from mlflow.types.schema import Array

from etf_rule_alerts.rules import evaluate_price_band

# Set on the served entity by the deploy step, so every response carries the
# Unity Catalog version that produced it.
VERSION_ENV_VAR = "ETF_ALERTS_MODEL_VERSION"


def build_signature(sigma_threshold: float) -> ModelSignature:
    inputs = Schema([
        ColSpec(DataType.string, "event_id"),
        ColSpec(DataType.string, "etf_id"),
        ColSpec(DataType.string, "venue"),
        ColSpec(DataType.double, "bid"),
        ColSpec(DataType.double, "ask"),
        ColSpec(DataType.double, "bid_mean"),
        ColSpec(DataType.double, "bid_std"),
        ColSpec(DataType.double, "ask_mean"),
        ColSpec(DataType.double, "ask_std"),
        ColSpec(DataType.long, "n_obs"),
    ])
    outputs = Schema([
        ColSpec(DataType.string, "event_id"),
        ColSpec(DataType.boolean, "alert"),
        ColSpec(DataType.double, "bid_z"),
        ColSpec(DataType.double, "ask_z"),
        ColSpec(Array(DataType.string), "breaches"),
        ColSpec(DataType.double, "max_abs_z"),
        ColSpec(Array(DataType.string), "reason_codes"),
        ColSpec(DataType.string, "rules_version"),
    ])
    params = ParamSchema([ParamSpec("sigma_threshold", DataType.double, float(sigma_threshold))])
    return ModelSignature(inputs=inputs, outputs=outputs, params=params)


class PriceBandRulesModel(PythonModel):
    def load_context(self, context):
        config = context.model_config or {}
        self.sigma_threshold = float(config["sigma_threshold"])
        self.sides = list(config["sides"])
        self.version = os.environ.get(VERSION_ENV_VAR, "unversioned")

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        threshold = float((params or {}).get("sigma_threshold", self.sigma_threshold))
        result = evaluate_price_band(model_input, threshold, self.sides)
        result["rules_version"] = self.version
        return result


mlflow.models.set_model(PriceBandRulesModel())
