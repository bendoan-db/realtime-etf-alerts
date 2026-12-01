"""Load and validate this directory's config.yaml.

The loader is deliberately self-contained: each directory of the template has
its own copy so that it can be used on its own.
"""

from __future__ import annotations

from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class LakebaseConfig(_Strict):
    project: str
    branch: str = "production"
    endpoint: str = "primary"
    database: str = "databricks_postgres"
    state_schema: str = "etf"
    log_schema: str = "etf_log"
    create_if_missing: bool = False
    log_retention_hours: int = Field(default=72, gt=0)

    @property
    def project_path(self) -> str:
        return f"projects/{self.project}"

    @property
    def endpoint_path(self) -> str:
        return f"projects/{self.project}/branches/{self.branch}/endpoints/{self.endpoint}"


class KafkaSourceConfig(_Strict):
    bootstrap_servers: str | None = None
    topic: str = "etf-quotes"
    starting_offsets: str = "latest"
    options: dict[str, str] = {}


class DeltaSourceConfig(_Strict):
    table: str | None = None


class SourceConfig(_Strict):
    type: Literal["simulator", "kafka", "delta"]
    kafka: KafkaSourceConfig = KafkaSourceConfig()
    delta: DeltaSourceConfig = DeltaSourceConfig()
    field_mapping: dict[str, str] = {}
    max_events_per_batch: int = Field(default=5000, gt=0)

    @model_validator(mode="after")
    def _source_settings_present(self):
        if self.type == "kafka" and not self.kafka.bootstrap_servers:
            raise ValueError("source.kafka.bootstrap_servers is required when source.type is kafka")
        if self.type == "delta" and not self.delta.table:
            raise ValueError("source.delta.table is required when source.type is delta")
        return self


class AnomalyKindConfig(_Strict):
    weight: float = Field(gt=0)
    duration_s: tuple[float, float]
    magnitude_bps: tuple[float, float] | None = None
    spread_multiple: tuple[float, float] | None = None


ANOMALY_KINDS = ("PRICE_SPIKE", "SPREAD_BLOWOUT", "VENUE_DISLOCATION")


class AnomaliesConfig(_Strict):
    slot_seconds: int = Field(gt=0)
    probability: float = Field(ge=0, le=1)
    kinds: dict[str, AnomalyKindConfig]

    @model_validator(mode="after")
    def _kinds_are_known(self):
        for name, kind in self.kinds.items():
            if name not in ANOMALY_KINDS:
                raise ValueError(f"unknown anomaly kind '{name}'; expected one of {ANOMALY_KINDS}")
            needs = "spread_multiple" if name == "SPREAD_BLOWOUT" else "magnitude_bps"
            if getattr(kind, needs) is None:
                raise ValueError(f"anomaly kind {name} requires `{needs}`")
            if kind.duration_s[1] > self.slot_seconds:
                raise ValueError(f"anomaly kind {name}: duration_s must fit inside slot_seconds")
        return self


class SimulatorConfig(_Strict):
    seed: int = 42
    n_etfs: int = Field(gt=0)
    venues: list[str] = Field(min_length=1)
    events_per_second: int = Field(gt=0, le=100_000)
    malformed_rate: float = Field(default=0.0, ge=0, le=1)
    bootstrap_hours: float = Field(default=6, gt=0)
    anomalies: AnomaliesConfig


class PipelineConfig(_Strict):
    name: str
    scoring_trigger_interval: str = "1 second"
    durable_trigger_interval: str = "1 minute"
    dedup_watermark: str = "10 minutes"


class FeaturesConfig(_Strict):
    ewma_span: int = Field(gt=1)
    min_observations: int = Field(ge=1)
    min_std_bps: float = Field(gt=0)
    clip_updates_at_sigma: float | None = Field(default=None, gt=0)


class FeatureTableConfig(_Strict):
    name: str
    lookback_hours: float = Field(gt=0)
    warmup_minutes: float = Field(default=30, ge=0)


class CircuitBreakerConfig(_Strict):
    failures: int = Field(default=3, ge=1)
    retry_after_seconds: float = Field(default=30, gt=0)


class RulesScoringConfig(_Strict):
    enabled: bool = True
    endpoint_name: str
    on_failure: Literal["local_model", "skip"] = "local_model"
    fallback_model: str | None = None
    fallback_alias: str = "champion"

    @model_validator(mode="after")
    def _fallback_model_present(self):
        if self.enabled and self.on_failure == "local_model" and not self.fallback_model:
            raise ValueError("scoring.rules.fallback_model is required when on_failure is local_model")
        return self


class ModelScoringConfig(_Strict):
    enabled: bool = True
    endpoint_name: str
    on_failure: Literal["skip"] = "skip"


class ScoringConfig(_Strict):
    timeout_ms: int = Field(default=500, gt=0)
    max_rows_per_request: int = Field(default=2000, gt=0)
    circuit_breaker: CircuitBreakerConfig = CircuitBreakerConfig()
    rules: RulesScoringConfig
    model: ModelScoringConfig


class AlertingConfig(_Strict):
    bucket_minutes: int = Field(gt=0)
    cooldown_seconds: float = Field(ge=0)
    priority_by_abs_z: dict[int, float] = Field(min_length=1)
    model_alert_priority: int = Field(ge=1)


class HistorySyncConfig(_Strict):
    interval_minutes: int = Field(default=5, gt=0, le=60)
    overlap_minutes: float = Field(default=10, ge=0)

    @model_validator(mode="after")
    def _interval_divides_an_hour(self):
        if 60 % self.interval_minutes:
            raise ValueError("history_sync.interval_minutes must divide 60")
        return self


class NarrativesConfig(_Strict):
    """Narrative dispatch: which alert events get a narrative, and how the endpoint is called."""

    enabled: bool = True
    endpoint_name: str = "etf-narratives"
    poll_interval: str = "1 second"
    events: list[Literal["raised", "updated"]] = Field(default=["raised", "updated"], min_length=1)
    priorities: list[int] = Field(default=[1, 2, 3], min_length=1)
    max_alerts_per_request: int = Field(default=16, gt=0)
    timeout_seconds: float = Field(default=60, gt=0)
    max_age_minutes: float = Field(default=30, gt=0)


class ValidationConfig(_Strict):
    window_minutes: float = Field(default=30, gt=0)
    latency_p50_ms: float = Field(gt=0)
    latency_p95_ms: float = Field(gt=0)
    min_recall_price_spike: float = Field(ge=0, le=1)
    min_narrative_coverage: float = Field(default=0.95, ge=0, le=1)
    narrative_latency_p95_s: float = Field(default=30, gt=0)


class Config(_Strict):
    catalog: str
    schema_: str = Field(alias="schema")
    lakebase: LakebaseConfig
    source: SourceConfig
    simulator: SimulatorConfig
    pipeline: PipelineConfig
    features: FeaturesConfig
    feature_table: FeatureTableConfig
    scoring: ScoringConfig
    alerting: AlertingConfig
    narratives: NarrativesConfig = NarrativesConfig()
    history_sync: HistorySyncConfig = HistorySyncConfig()
    validation: ValidationConfig

    @model_validator(mode="after")
    def _narrative_priorities_exist(self):
        possible = set(self.alerting.priority_by_abs_z) | {self.alerting.model_alert_priority}
        unknown = sorted(set(self.narratives.priorities) - possible)
        if unknown:
            raise ValueError(
                f"narratives.priorities {unknown} are not priorities an alert can have; "
                f"`alerting` defines {sorted(possible)}"
            )
        return self

    def qualified(self, name: str) -> str:
        """Resolve a bare name against catalog.schema; keep three-part names as written."""
        parts = name.split(".")
        if len(parts) == 1:
            return f"{self.catalog}.{self.schema_}.{name}"
        if len(parts) == 3:
            return name
        raise ValueError(f"'{name}' must be a bare name or a three-part catalog.schema.name")

    def to_json(self) -> str:
        return self.model_dump_json(by_alias=True)

    @classmethod
    def from_json(cls, payload: str) -> "Config":
        return cls.model_validate_json(payload)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str, env: str) -> Config:
    """Read config.yaml, apply the `environments.<env>` overrides, and validate."""
    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}
    environments = raw.pop("environments", None) or {}
    if env not in environments:
        raise ValueError(f"environment '{env}' is not defined under `environments` in {path}")
    return Config.model_validate(_deep_merge(raw, environments[env] or {}))
