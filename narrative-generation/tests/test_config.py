import pytest
import yaml
from pydantic import ValidationError

from etf_narratives.config import load_config
from etf_narratives.generate import Settings
from helpers import CONFIG_PATH


def write(tmp_path, mutate) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_shipped_config_loads_for_every_environment():
    dev = load_config(str(CONFIG_PATH), "dev")
    prod = load_config(str(CONFIG_PATH), "prod")
    assert dev.model_full_name == "ssa_team_sandbox_classic_catalog.etf_alerting.etf_narrative_model"
    assert dev.endpoint_name == "etf-narratives"
    assert dev.llm.endpoint_name == "databricks-claude-sonnet-5-5"
    assert dev.llm.request == {"max_tokens": 4000, "output_config": {"effort": "low"}}
    assert dev.narrative.max_words == 70 and dev.narrative.require_grounded_numbers is True
    assert dev.serving.scale_to_zero is True and prod.serving.scale_to_zero is False
    assert prod.catalog == "<prod-catalog>"


def test_the_llm_is_a_parameter_and_can_differ_per_environment(tmp_path):
    path = write(tmp_path, lambda raw: raw["environments"].update(
        {"qa": {"llm": {"endpoint_name": "my-provisioned-llm", "request": {"max_tokens": 800}}}}
    ))
    qa, dev = load_config(path, "qa"), load_config(path, "dev")
    assert qa.llm.endpoint_name == "my-provisioned-llm"
    assert qa.llm.request == {"max_tokens": 800, "output_config": {"effort": "low"}}      # deep-merged
    assert qa.llm.timeout_seconds == 20
    assert dev.llm.endpoint_name == "databricks-claude-sonnet-5-5"


def test_model_settings_are_what_the_served_model_reads():
    cfg = load_config(str(CONFIG_PATH), "dev")
    settings = Settings.from_model_config(cfg.model_settings())
    assert settings.llm_endpoint == cfg.llm.endpoint_name and settings.llm_request == cfg.llm.request
    assert settings.llm_timeout_seconds == 20 and settings.max_parallel_calls == 8
    assert settings.max_words == 70 and settings.require_grounded_numbers is True
    assert settings.feature_descriptions["spread_ratio"] == "bid-ask spread relative to its rolling average"
    assert len(settings.feature_descriptions) == 9


def test_unknown_environment_is_rejected():
    with pytest.raises(ValueError, match="staging"):
        load_config(str(CONFIG_PATH), "staging")


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["llm"].update({"enabled": False}),                 # there is no switch that bypasses the LLM
    lambda raw: raw["llm"].update({"endpoint_name": ""}),
    lambda raw: raw["llm"].update({"max_parallel_calls": 0}),
    lambda raw: raw["llm"]["request"].update({"messages": []}),
    lambda raw: raw["narrative"].update({"max_word": 50}),
    lambda raw: raw["narrative"].update({"max_words": 0}),
    lambda raw: raw.pop("llm"),
])
def test_invalid_settings_are_rejected(tmp_path, mutate):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, mutate), "dev")


def test_three_part_names_are_kept_as_written():
    cfg = load_config(str(CONFIG_PATH), "dev")
    assert cfg.qualified("other.schema.model") == "other.schema.model"
    with pytest.raises(ValueError):
        cfg.qualified("schema.model")
