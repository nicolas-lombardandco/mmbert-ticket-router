"""Strict loader and validator for config/finops_catalog.json (zero hardcoded pricing)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mmBert_router.config import ConfigurationError


class FinOpsAssumptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    safe_load_ratio: float = Field(gt=0.0, le=1.0, default=0.70)
    default_system_prompt_tokens: int = Field(ge=0, le=16000, default=500)
    default_ticket_tokens: int = Field(ge=1, le=16000, default=250)
    default_output_tokens: int = Field(ge=1, le=16000, default=120)
    notes: str | None = None


class SelfHostedPricing(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = "self_hosted"
    label: str
    monthly_cost_eur: float = Field(gt=0.0)
    marginal_cost_per_1m_eur: float = Field(ge=0.0, default=0.0)
    hosting_region: str = "UE"


class LlmProviderPricing(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    provider: str
    model: str
    tier: str
    input_usd_per_1m: float = Field(ge=0.0)
    cached_input_usd_per_1m: float | None = Field(ge=0.0, default=None)
    output_usd_per_1m: float = Field(ge=0.0)
    eu_residency_uplift_pct: float = Field(ge=0.0, le=200.0, default=0.0)
    supports_prompt_caching: bool = False
    cached_input_discount: float = Field(ge=0.0, le=0.95, default=0.0)
    source_url: str


class FinOpsCatalog(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.0.0"
    pricing_updated_at: str
    eur_per_usd: float = Field(gt=0.0, le=10.0)
    assumptions: FinOpsAssumptions = Field(default_factory=FinOpsAssumptions)
    self_hosted: SelfHostedPricing
    llm_providers: list[LlmProviderPricing] = Field(min_length=1)


def load_finops_catalog(path: Path) -> FinOpsCatalog:
    """Load and validate the FinOps pricing catalog fail-fast."""
    if not path.is_file():
        raise ConfigurationError(f"FinOps catalog not found at {path}.")
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Invalid JSON in FinOps catalog {path}: {exc}") from exc
    try:
        return FinOpsCatalog.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid FinOps catalog schema in {path}: {exc}") from exc
