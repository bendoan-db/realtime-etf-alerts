"""MLflow pyfunc wrapper for the narrative function.

Logged with the "models from code" pattern: MLflow stores this file and runs it
when the model is loaded. The prompt, the limits, and the LLM settings come from
`model_config`, which is filled from config.yaml when the model is logged.

The model takes no request parameters: nothing a caller sends can route an
alert around the LLM.
"""

from __future__ import annotations

import os

import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.pyfunc import PythonModel
from mlflow.types import ColSpec, DataType, Schema

from etf_narratives.generate import Settings, narrate_frame

# Set on the served entity by the deploy step, so every response carries the
# Unity Catalog version that produced it.
VERSION_ENV_VAR = "ETF_ALERTS_MODEL_VERSION"


def build_signature() -> ModelSignature:
    inputs = Schema([
        ColSpec(DataType.string, "event_id"),
        ColSpec(DataType.string, "payload"),            # the alert event payload, as a JSON string
    ])
    outputs = Schema([
        ColSpec(DataType.string, "event_id"),
        ColSpec(DataType.string, "narrative", required=False),
        ColSpec(DataType.string, "narrative_source", required=False),
        ColSpec(DataType.string, "llm_endpoint", required=False),
        ColSpec(DataType.long, "prompt_tokens", required=False),
        ColSpec(DataType.long, "completion_tokens", required=False),
        ColSpec(DataType.double, "generation_ms", required=False),
        ColSpec(DataType.string, "error", required=False),
        ColSpec(DataType.string, "narrative_version"),
    ])
    return ModelSignature(inputs=inputs, outputs=outputs)


class NarrativeModel(PythonModel):
    def load_context(self, context):
        self.settings = Settings.from_model_config(context.model_config or {})
        self.version = os.environ.get(VERSION_ENV_VAR, "unversioned")

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return narrate_frame(model_input, self.settings, self.version)


mlflow.models.set_model(NarrativeModel())
