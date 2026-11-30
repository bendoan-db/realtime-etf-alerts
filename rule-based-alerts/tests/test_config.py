from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from etf_rule_alerts.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def write(tmp_path, mutate) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_shipped_config_loads_for_every_environment():
    dev = load_config(str(CONFIG_PATH), "dev")
    prod = load_config(str(CONFIG_PATH), "prod")
    assert dev.model_full_name == "ssa_team_sandbox_classic_catalog.etf_alerting.etf_rules_model"
    assert dev.rules.price_band.sigma_threshold == 2.0
    assert dev.serving.scale_to_zero is True
    assert prod.serving.scale_to_zero is False
    assert prod.catalog == "<prod-catalog>"


def test_environment_overrides_are_deep_merged(tmp_path):
    path = write(tmp_path, lambda raw: raw["environments"].update(
        {"qa": {"rules": {"price_band": {"sigma_threshold": 3.0}}}}
    ))
    cfg = load_config(path, "qa")
    assert cfg.rules.price_band.sigma_threshold == 3.0
    assert cfg.rules.price_band.sides == ["bid", "ask"]


def test_unknown_environment_is_rejected():
    with pytest.raises(ValueError, match="staging"):
        load_config(str(CONFIG_PATH), "staging")


def test_unknown_keys_are_rejected(tmp_path):
    path = write(tmp_path, lambda raw: raw["rules"]["price_band"].update({"sigma_treshold": 3.0}))
    with pytest.raises(ValidationError):
        load_config(path, "dev")


def test_invalid_values_are_rejected(tmp_path):
    path = write(tmp_path, lambda raw: raw["rules"]["price_band"].update({"sides": ["mid"]}))
    with pytest.raises(ValidationError):
        load_config(path, "dev")


def test_three_part_names_are_kept_as_written():
    cfg = load_config(str(CONFIG_PATH), "dev")
    assert cfg.qualified("other.schema.model") == "other.schema.model"
    with pytest.raises(ValueError):
        cfg.qualified("schema.model")
