"""Train the anomaly model and register it in Unity Catalog.

Entry point of the `train` task of the `ml_train_deploy` job:

    ml_train --config <path to config.yaml> --env <environment>

The model trains on the feature table published by the etl component and never
computes a feature itself, so it scores exactly what the stream serves.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.ensemble import IsolationForest

import etf_ml_alerts
from etf_ml_alerts.config import Config, load_config
from etf_ml_alerts.evaluate import LABEL_COLUMNS, anomaly_recall, evaluate, label_quotes
from etf_ml_alerts.model import anomaly_scores, build_signature, shap_direction

ID_COLUMNS = ["event_id", "etf_id", "venue", "event_time"]


@dataclass
class Trained:
    estimator: IsolationForest
    threshold: float
    shap_sign: float
    scores: np.ndarray              # anomaly score of every training row


def load_training_frame(spark, cfg: Config) -> pd.DataFrame:
    """Read the feature table for the training window, sampled down to `max_rows`."""
    table = cfg.qualified(cfg.training.feature_table)
    if not spark.catalog.tableExists(table):
        raise SystemExit(f"feature table {table} does not exist; run etl_build_features in the etl component")
    features = spark.table(table)
    missing = [name for name in [*ID_COLUMNS, *cfg.model.features] if name not in features.columns]
    if missing:
        raise SystemExit(f"feature table {table} has no column(s) {missing}; check model.features in config.yaml")

    since = int((time.time() - cfg.training.lookback_hours * 3600) * 1e6)
    window = features.where(f"event_time >= timestamp_micros({since})").select(*ID_COLUMNS, *cfg.model.features)
    available = window.count()
    if available == 0:
        raise SystemExit(f"feature table {table} has no rows in the last {cfg.training.lookback_hours:g} hours")
    if available > cfg.training.max_rows:
        window = window.sample(fraction=cfg.training.max_rows / available, seed=42)
    frame = window.toPandas()
    print(f"training frame: {len(frame):,} of {available:,} quotes from {table}")
    return frame


def load_labels(spark, cfg: Config, frame: pd.DataFrame) -> pd.DataFrame | None:
    """Labelled anomaly windows that overlap the training frame, if a labels table is configured."""
    if not cfg.training.labels_table:
        return None
    table = cfg.qualified(cfg.training.labels_table)
    if not spark.catalog.tableExists(table):
        print(f"labels table {table} does not exist; skipping evaluation")
        return None
    first, last = pd.to_datetime(frame["event_time"]).min(), pd.to_datetime(frame["event_time"]).max()
    labels = (
        spark.table(table)
        .where(f"end_time >= '{first}' AND start_time <= '{last}'")
        .select(*LABEL_COLUMNS)
        .toPandas()
    )
    return labels if len(labels) else None


def fit(frame: pd.DataFrame, cfg: Config) -> Trained:
    """Fit the estimator and set the alert threshold from the training scores."""
    values = frame[cfg.model.features].to_numpy("float64")
    if not np.isfinite(values).all():
        raise ValueError("training features contain missing or infinite values")
    estimator = IsolationForest(**cfg.model.hyperparameters).fit(values)
    scores = anomaly_scores(estimator, values)
    threshold = float(np.quantile(scores, cfg.model.threshold.quantile))

    # Measure the explainer's direction on a sample that includes the most anomalous rows.
    sample = np.vstack([values[np.argsort(-scores)[:200]], values[:300]])
    shap_sign = shap_direction(shap.TreeExplainer(estimator), estimator, sample)
    return Trained(estimator=estimator, threshold=threshold, shap_sign=shap_sign, scores=scores)


def log_model(cfg: Config, trained: Trained, example: pd.DataFrame, registered_model_name: str | None = None):
    """Log the pyfunc model with its estimator and metadata as artifacts."""
    package_dir = os.path.dirname(os.path.abspath(etf_ml_alerts.__file__))
    explain = cfg.model.explain
    metadata = {
        "features": list(cfg.model.features),
        "threshold": trained.threshold,
        "shap_sign": trained.shap_sign,
        "explain": {"mode": explain.mode, "top_k": explain.top_k, "max_rows": explain.max_rows},
    }
    with tempfile.TemporaryDirectory() as workdir:
        estimator_path = os.path.join(workdir, "estimator.joblib")
        metadata_path = os.path.join(workdir, "metadata.json")
        joblib.dump(trained.estimator, estimator_path)
        with open(metadata_path, "w") as handle:
            json.dump(metadata, handle, indent=2)
        return mlflow.pyfunc.log_model(
            name="model",
            python_model=os.path.join(package_dir, "model.py"),
            code_paths=[package_dir],
            artifacts={"estimator": estimator_path, "metadata": metadata_path},
            signature=build_signature(cfg.model.features, explain.mode, explain.top_k),
            input_example=example[["event_id", *cfg.model.features]],
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"shap=={shap.__version__}",
                f"joblib=={joblib.__version__}",
                f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}",
            ],
            registered_model_name=registered_model_name,
        )


def example_rows(frame: pd.DataFrame, trained: Trained, rows: int = 5) -> pd.DataFrame:
    """A small input example: the most anomalous training rows plus a few ordinary ones."""
    most_anomalous = np.argsort(-trained.scores)[:2]
    ordinary = np.argsort(trained.scores)[: rows - 2]
    return frame.iloc[np.concatenate([most_anomalous, ordinary])].reset_index(drop=True)


def set_experiment(experiment_path: str) -> str:
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    path = experiment_path.replace("{user}", w.current_user.me().user_name)
    w.workspace.mkdirs(os.path.dirname(path))
    mlflow.set_experiment(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--env", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, args.env)

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    frame = load_training_frame(spark, cfg)
    labels = load_labels(spark, cfg, frame)

    mlflow.set_registry_uri("databricks-uc")
    print(f"experiment: {set_experiment(cfg.experiment_path)}")
    with mlflow.start_run(run_name="ml_train"):
        mlflow.log_params({
            "model_type": cfg.model.type,
            "features": ",".join(cfg.model.features),
            "threshold_quantile": cfg.model.threshold.quantile,
            "training_rows": len(frame),
            **{f"hp_{key}": value for key, value in cfg.model.hyperparameters.items()},
        })
        trained = fit(frame, cfg)
        flagged = trained.scores >= trained.threshold
        mlflow.log_metrics({"threshold": trained.threshold, "flagged_share": float(flagged.mean())})
        print(f"threshold {trained.threshold:.4f}; {int(flagged.sum()):,} of {len(frame):,} training quotes flagged")

        if labels is not None:
            metrics = evaluate(trained.scores, flagged, label_quotes(frame, labels))
            metrics.update(anomaly_recall(frame, flagged, labels))
            mlflow.log_metrics(metrics)
            print("evaluation against labelled anomalies:")
            for name, value in metrics.items():
                print(f"  {name}: {value:.4f}" if value < 1000 else f"  {name}: {value:,.0f}")

        info = log_model(cfg, trained, example_rows(frame, trained), registered_model_name=cfg.model_full_name)
    print(f"registered {cfg.model_full_name} version {info.registered_model_version}")


if __name__ == "__main__":
    main()
