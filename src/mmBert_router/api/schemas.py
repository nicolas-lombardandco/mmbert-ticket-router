"""Pydantic v2 API contracts for OpenAPI 3.1."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mmBert_router.core.domain import (
    DecisionStage,
    ExecutionMode,
    Language,
    PiiType,
    Priority,
    RoutingStatus,
    Team,
    TicketChannel,
    TriageDecision,
)


class TriageRequest(BaseModel):
    """Input payload for POST /v1/triage."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Raw customer ticket text to triage (never stored persistently).",
        examples=[
            "Bonjour, le module de facturation est bloqué depuis 08h15 pour tous nos clients."
        ],
    )
    channel: TicketChannel = Field(
        default=TicketChannel.WEB_FORM,
        description="Indicative origin channel.",
    )
    execution_mode: ExecutionMode = Field(
        default=ExecutionMode.STANDARD,
        description="Allow Stage 1 deterministic fallback when CPU queue is saturated.",
    )
    include_scores: bool = Field(
        default=True,
        description="Include full team probability distribution in the response.",
    )
    bypass_cache: bool = Field(
        default=False,
        description="Bypass the bounded LRU cache to measure live CPU inference latency.",
    )

    @field_validator("text")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Ticket text must not be empty or whitespace-only.")
        return value


class TeamProbabilitySchema(BaseModel):
    team: Team
    probability: float = Field(ge=0.0, le=1.0)


class CriticalFlagSchema(BaseModel):
    active: bool
    probability: float = Field(ge=0.0, le=1.0)


class LatencyBreakdownSchema(BaseModel):
    stage1_ms: float
    queue_wait_ms: float
    stage2_ms: float
    stage3_ms: float
    total_ms: float
    cache_hit: bool


class TriageResponse(BaseModel):
    """Full explainable triage decision returned by POST /v1/triage."""

    request_id: str
    model_version: str
    policy_version: str
    inference_backend: str | None = None
    status: RoutingStatus
    degraded_mode: bool
    stage: DecisionStage
    primary_team: Team
    team_ranking: list[TeamProbabilitySchema]
    top_margin: float = Field(ge=0.0, le=1.0)
    priority: Priority
    priority_score: float = Field(ge=0.0, le=1.0)
    churn_risk: CriticalFlagSchema
    legal_escalation: CriticalFlagSchema
    hostility_abuse: CriticalFlagSchema
    language: Language
    language_confidence: float = Field(ge=0.0, le=1.0)
    triggered_rules: list[str]
    pii_types_detected: list[PiiType]
    decision_reasons: list[str]
    input_truncated: bool
    input_tokens: int = 0
    effective_tokens: int = 0
    max_input_tokens: int = 0
    hygiene_applied: list[str] = Field(default_factory=list)
    team_needs_confirmation: bool = False
    latency: LatencyBreakdownSchema
    fallback_note: str | None = None

    @classmethod
    def from_domain(
        cls,
        decision: TriageDecision,
        *,
        include_scores: bool = True,
    ) -> TriageResponse:
        ranking = (
            [
                TeamProbabilitySchema(team=e.team, probability=e.probability)
                for e in decision.team_ranking
            ]
            if include_scores
            else [
                TeamProbabilitySchema(
                    team=decision.team_ranking[0].team,
                    probability=decision.team_ranking[0].probability,
                )
            ]
        )
        return cls(
            request_id=decision.request_id,
            model_version=decision.model_version,
            policy_version=decision.policy_version,
            inference_backend=decision.inference_backend,
            status=decision.status,
            degraded_mode=decision.degraded_mode,
            stage=decision.stage,
            primary_team=decision.primary_team,
            team_ranking=ranking,
            top_margin=decision.top_margin,
            priority=decision.priority,
            priority_score=decision.priority_score,
            churn_risk=CriticalFlagSchema(
                active=decision.churn_risk.active,
                probability=decision.churn_risk.probability,
            ),
            legal_escalation=CriticalFlagSchema(
                active=decision.legal_escalation.active,
                probability=decision.legal_escalation.probability,
            ),
            hostility_abuse=CriticalFlagSchema(
                active=decision.hostility_abuse.active,
                probability=decision.hostility_abuse.probability,
            ),
            language=decision.language,
            language_confidence=decision.language_confidence,
            triggered_rules=list(decision.triggered_rules),
            pii_types_detected=list(decision.pii_types_detected),
            decision_reasons=list(decision.decision_reasons),
            input_truncated=decision.input_truncated,
            input_tokens=decision.input_tokens,
            effective_tokens=decision.effective_tokens,
            max_input_tokens=decision.max_input_tokens,
            hygiene_applied=list(decision.hygiene_applied),
            team_needs_confirmation=decision.team_needs_confirmation,
            latency=LatencyBreakdownSchema(
                stage1_ms=decision.latency.stage1_ms,
                queue_wait_ms=decision.latency.queue_wait_ms,
                stage2_ms=decision.latency.stage2_ms,
                stage3_ms=decision.latency.stage3_ms,
                total_ms=decision.latency.total_ms,
                cache_hit=decision.latency.cache_hit,
            ),
            fallback_note=decision.fallback_note,
        )


class TokenCountRequest(BaseModel):
    """Input payload for POST /v1/tokens/count."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., max_length=16000)


class TokenCountResponse(BaseModel):
    """Exact token count computed by the active in-memory tokenizer (no ML inference)."""

    raw_tokens: int = Field(ge=0)
    effective_tokens: int = Field(ge=0)
    max_input_tokens: int = Field(ge=1)
    exceeds_limit: bool
    hygiene_applied: list[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    """Dynamic runtime capabilities exposed to the frontend and API clients."""

    model_version: str
    policy_version: str
    inference_backend: str
    max_input_tokens: int = Field(ge=1)
    over_limit_policy: str
    truncation_head_ratio: float
    max_payload_bytes: int = Field(ge=1)
    max_text_chars: int = Field(ge=1)
    supported_languages: list[str]
    supported_teams: list[str]
    hygiene_enabled: bool


class ProblemDetails(BaseModel):
    """RFC 9457 Problem Details error response."""

    type: str
    title: str
    status: int
    detail: str
    request_id: str | None = None
    extra: dict[str, Any] | None = None
