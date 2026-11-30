"""Load and validate this directory's config.yaml.

The loader is deliberately self-contained: each directory of the template has
its own copy so that it can be used on its own.
"""

from __future__ import annotations

from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PriceBandConfig(_Strict):
    sigma_threshold: float = Field(gt=0)
    sides: list[Literal["bid", "ask"]] = Field(min_length=1)


class RulesConfig(_Strict):
    price_band: PriceBandConfig


class ServingConfig(_Strict):
    workload_size: str = "Small"
    scale_to_zero: bool = False
    ready_timeout_minutes: int = Field(default=45, gt=0)


class Config(_Strict):
    catalog: str
    schema_: str = Field(alias="schema")
    model_name: str
    model_alias: str = "champion"
    endpoint_name: str
    experiment_path: str
    rules: RulesConfig
    serving: ServingConfig = ServingConfig()

    def qualified(self, name: str) -> str:
        """Resolve a bare name against catalog.schema; keep three-part names as written."""
        parts = name.split(".")
        if len(parts) == 1:
            return f"{self.catalog}.{self.schema_}.{name}"
        if len(parts) == 3:
            return name
        raise ValueError(f"'{name}' must be a bare name or a three-part catalog.schema.name")

    @property
    def model_full_name(self) -> str:
        return self.qualified(self.model_name)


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
