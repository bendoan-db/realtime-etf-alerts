import mlflow
import pytest

from etf_ml_alerts.config import load_config
from etf_ml_alerts.train import example_rows, fit, log_model
from helpers import CONFIG_PATH, synthetic_features


@pytest.fixture(scope="session")
def cfg():
    """The shipped configuration with a smaller forest, to keep tests fast."""
    cfg = load_config(str(CONFIG_PATH), "dev")
    hyperparameters = {**cfg.model.hyperparameters, "n_estimators": 60}
    return cfg.model_copy(update={"model": cfg.model.model_copy(update={"hyperparameters": hyperparameters})})


@pytest.fixture(scope="session")
def data():
    return synthetic_features()


@pytest.fixture(scope="session")
def trained(cfg, data):
    return fit(data[0], cfg)


@pytest.fixture(scope="session")
def model_uri(cfg, data, trained, tmp_path_factory):
    store = tmp_path_factory.mktemp("mlruns")
    mlflow.set_tracking_uri(f"sqlite:///{store}/mlflow.db")
    mlflow.set_experiment("anomaly-model-test")
    with mlflow.start_run():
        info = log_model(cfg, trained, example_rows(data[0], trained))
    return info.model_uri
