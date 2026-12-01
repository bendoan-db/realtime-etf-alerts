import pytest
import yaml
from pydantic import ValidationError

from etf_etl.config import Config, load_config
from helpers import CONFIG_PATH


def write(tmp_path, mutate) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_shipped_config_loads_for_every_environment():
    dev, prod = load_config(str(CONFIG_PATH), "dev"), load_config(str(CONFIG_PATH), "prod")
    assert dev.qualified("silver_etf_quotes") == "ssa_team_sandbox_classic_catalog.etf_alerting.silver_etf_quotes"
    assert dev.lakebase.endpoint_path == "projects/etf-alerting/branches/production/endpoints/primary"
    assert prod.catalog == "<prod-catalog>" and prod.lakebase.project == "<prod-lakebase-project>"
    assert prod.lakebase.branch == "production"            # untouched keys survive the override
    assert dev.alerting.priority_by_abs_z == {1: 4.0, 2: 3.0, 3: 2.0}


def test_narratives_default_to_every_alert_at_every_priority(cfg):
    narratives = cfg.narratives
    assert narratives.enabled and narratives.endpoint_name == "etf-narratives"
    assert narratives.events == ["raised", "updated"]
    assert set(narratives.priorities) == set(cfg.alerting.priority_by_abs_z) | {cfg.alerting.model_alert_priority}


def test_narrative_priorities_are_a_parameter(tmp_path):
    cfg = load_config(write(tmp_path, lambda raw: raw["narratives"].update({"priorities": [1, 2]})), "dev")
    assert cfg.narratives.priorities == [1, 2]


def test_json_round_trip(cfg):
    assert Config.from_json(cfg.to_json()) == cfg


def test_unknown_environment_and_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="staging"):
        load_config(str(CONFIG_PATH), "staging")
    path = write(tmp_path, lambda raw: raw["features"].update({"ewma_spam": 10}))
    with pytest.raises(ValidationError):
        load_config(path, "dev")


@pytest.mark.parametrize("mutate, message", [
    (lambda raw: raw["source"].update({"type": "kafka"}), "bootstrap_servers"),
    (lambda raw: raw["source"].update({"type": "delta"}), "source.delta.table"),
    (lambda raw: raw["history_sync"].update({"interval_minutes": 7}), "divide 60"),
    (lambda raw: raw["simulator"]["anomalies"]["kinds"].update({"FLASH_CRASH": {"weight": 1, "duration_s": [1, 2]}}),
     "unknown anomaly kind"),
    (lambda raw: raw["simulator"]["anomalies"]["kinds"]["SPREAD_BLOWOUT"].pop("spread_multiple"), "spread_multiple"),
    (lambda raw: raw["scoring"]["rules"].update({"fallback_model": None}), "fallback_model"),
    (lambda raw: raw["narratives"].update({"priorities": [1, 5]}), "not priorities an alert can have"),
    (lambda raw: raw["narratives"].update({"priorities": []}), "priorities"),
    (lambda raw: raw["narratives"].update({"events": ["closed"]}), "events"),
])
def test_inconsistent_settings_are_rejected(tmp_path, mutate, message):
    with pytest.raises(ValidationError, match=message):
        load_config(write(tmp_path, mutate), "dev")


def test_three_part_names_are_kept_as_written(cfg):
    assert cfg.qualified("other.schema.table") == "other.schema.table"
    with pytest.raises(ValueError):
        cfg.qualified("schema.table")
