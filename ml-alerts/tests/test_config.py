import pytest
import yaml
from pydantic import ValidationError

from etf_ml_alerts.config import load_config
from helpers import CONFIG_PATH


def write(tmp_path, mutate) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_shipped_config_loads_for_every_environment():
    dev, prod = load_config(str(CONFIG_PATH), "dev"), load_config(str(CONFIG_PATH), "prod")
    assert dev.model_full_name == "ssa_team_sandbox_classic_catalog.etf_alerting.etf_anomaly_model"
    assert dev.qualified(dev.training.feature_table) == "ssa_team_sandbox_classic_catalog.etf_alerting.gold_quote_features"
    assert dev.model.features == ["bid_z", "ask_z", "spread_ratio", "ret_z", "venue_dispersion_bps"]
    assert dev.model.threshold.quantile == 0.999
    assert dev.serving.scale_to_zero is True and prod.serving.scale_to_zero is False
    assert prod.catalog == "<prod-catalog>"


def test_labels_table_is_optional(tmp_path):
    cfg = load_config(write(tmp_path, lambda raw: raw["training"].update({"labels_table": None})), "dev")
    assert cfg.training.labels_table is None


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["model"].update({"features": []}),
    lambda raw: raw["model"]["threshold"].update({"quantile": 1.5}),
    lambda raw: raw["model"]["explain"].update({"mode": "sometimes"}),
    lambda raw: raw["model"].update({"type": "autoencoder"}),
    lambda raw: raw["training"].update({"feature_tabel": "x"}),
])
def test_invalid_settings_are_rejected(tmp_path, mutate):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, mutate), "dev")


def test_unknown_environment_is_rejected():
    with pytest.raises(ValueError, match="staging"):
        load_config(str(CONFIG_PATH), "staging")
