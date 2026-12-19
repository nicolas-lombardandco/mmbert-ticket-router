"""Immutable domain models, closed taxonomy enums, and invariant validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

TAXONOMY_VERSION = "1.0.0"
PROBABILITY_SUM_TOLERANCE = 0.05


class DomainValidationError(ValueError):
    """Raised when a domain object violates a structural or mathematical invariant."""


class Team(StrEnum):
    FACTURATION = "facturation"
    SUPPORT_TECHNIQUE = "support_technique"
    SECURITE_RGPD = "securite_rgpd"
    COMMERCIAL = "commercial"
    LITIGE_JURIDIQUE = "litige_juridique"
    AUTRE = "autre"


class Priority(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Language(StrEnum):
    FR = "fr"
    EN = "en"
    ES = "es"
    AR = "ar"


class RoutingStatus(StrEnum):
    AUTO_ROUTE = "AUTO_ROUTE"
    HUMAN_TRIAGE = "HUMAN_TRIAGE"
    PRIORITY_ESCALATION = "PRIORITY_ESCALATION"


class DecisionStage(StrEnum):
    STAGE_1_DETERMINISTIC = "STAGE_1_DETERMINISTIC"
    STAGE_2_MMBERT_NEURAL = "STAGE_2_MMBERT_NEURAL"
    STAGE_2_STUB_DEV = "STAGE_2_STUB_DEV"
    STAGE_1_FALLBACK = "STAGE_1_FALLBACK"


class TicketChannel(StrEnum):
    EMAIL = "email"
    CHAT = "chat"
    WEB_FORM = "web_form"
    API = "api"


class ExecutionMode(StrEnum):
    STANDARD = "standard"
    DETERMINISTIC_FALLBACK_ALLOWED = "deterministic_fallback_allowed"


class PiiType(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    IBAN = "iban"
    CREDIT_CARD = "credit_card"
    NIR = "nir"


ALL_TEAMS: tuple[Team, ...] = tuple(Team)
ALL_LANGUAGES: tuple[Language, ...] = tuple(Language)
ALL_PRIORITIES: tuple[Priority, ...] = tuple(Priority)


def _check_prob(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise DomainValidationError(f"{name} must be a float, got {type(value).__name__}.")
    if math.isnan(value) or math.isinf(value) or value < 0.0 or value > 1.0:
        raise DomainValidationError(f"{name} must be in [0.0, 1.0], got {value}.")


@dataclass(frozen=True, slots=True)
class NormalizedTicket:
    """Output of Stage 1A normalization and PII hygiene."""

    raw_char_count: int
    cleaned_text: str
    masked_text: str
    detected_pii_types: tuple[PiiType, ...] = ()
    input_truncated: bool = False
    estimated_tokens: int = 0
    full_cleaned_text: str = ""

    def __post_init__(self) -> None:
        if self.raw_char_count < 0:
            raise DomainValidationError("raw_char_count must be >= 0.")
        if self.estimated_tokens < 0:
            raise DomainValidationError("estimated_tokens must be >= 0.")
        if not self.full_cleaned_text and self.cleaned_text:
            object.__setattr__(self, "full_cleaned_text", self.cleaned_text)


@dataclass(frozen=True, slots=True)
class ModelPrediction:
    """Validated multi-head raw probability output from an InferenceBackend."""

    team_probs: dict[Team, float]
    priority_score: float
    churn_risk_prob: float
    legal_escalation_prob: float
    hostility_abuse_prob: float
    language_probs: dict[Language, float]

    def __post_init__(self) -> None:
        expected_teams = set(ALL_TEAMS)
        actual_teams = set(self.team_probs.keys())
        if actual_teams != expected_teams:
            missing = expected_teams - actual_teams
            extra = actual_teams - expected_teams
            raise DomainValidationError(
                f"team_probs must contain all 6 teams. missing={missing}, extra={extra}"
            )
        for team, prob in self.team_probs.items():
            _check_prob(f"team_probs[{team.value}]", prob)
        team_sum = sum(self.team_probs.values())
        if abs(team_sum - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise DomainValidationError(
                f"team_probs must sum to ~1.0 (±{PROBABILITY_SUM_TOLERANCE}), got {team_sum:.4f}."
            )

        _check_prob("priority_score", self.priority_score)
        _check_prob("churn_risk_prob", self.churn_risk_prob)
        _check_prob("legal_escalation_prob", self.legal_escalation_prob)
        _check_prob("hostility_abuse_prob", self.hostility_abuse_prob)

        if not self.language_probs:
            raise DomainValidationError("language_probs must not be empty.")
        expected_langs = set(ALL_LANGUAGES)
        if not set(self.language_probs.keys()).issubset(expected_langs):
            unknown = set(self.language_probs) - expected_langs
            raise DomainValidationError(f"language_probs contains unknown languages: {unknown}")
        for lang, prob in self.language_probs.items():
            _check_prob(f"language_probs[{lang.value}]", prob)
        lang_sum = sum(self.language_probs.values())
        if lang_sum <= 0.0 or lang_sum > 1.0 + PROBABILITY_SUM_TOLERANCE:
            raise DomainValidationError(f"language_probs sum out of bounds: {lang_sum:.4f}.")


@dataclass(frozen=True, slots=True)
class DeterministicRuleHit:
    """High-certainty Stage 1B rule match or non-blocking hint."""

    rule_id: str
    team: Team
    priority: Priority
    short_circuit: bool
    legal_escalation: bool = False
    hostility_abuse: bool = False
    churn_risk: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CriticalFlagResult:
    active: bool
    probability: float

    def __post_init__(self) -> None:
        _check_prob("CriticalFlagResult.probability", self.probability)


@dataclass(frozen=True, slots=True)
class TeamProbabilityEntry:
    team: Team
    probability: float

    def __post_init__(self) -> None:
        _check_prob(f"TeamProbabilityEntry[{self.team.value}]", self.probability)


@dataclass(frozen=True, slots=True)
class LatencyBreakdown:
    stage1_ms: float
    queue_wait_ms: float
    stage2_ms: float
    stage3_ms: float
    total_ms: float
    cache_hit: bool = False

    def __post_init__(self) -> None:
        for name in ("stage1_ms", "queue_wait_ms", "stage2_ms", "stage3_ms", "total_ms"):
            val = getattr(self, name)
            if math.isnan(val) or math.isinf(val) or val < 0.0:
                raise DomainValidationError(f"{name} must be finite and >= 0, got {val}.")


@dataclass(frozen=True, slots=True)
class TriageDecision:
    """Complete immutable routing decision returned by HybridTicketRouter."""

    request_id: str
    model_version: str
    policy_version: str
    status: RoutingStatus
    degraded_mode: bool
    stage: DecisionStage
    primary_team: Team
    team_ranking: tuple[TeamProbabilityEntry, ...]
    top_margin: float
    priority: Priority
    priority_score: float
    churn_risk: CriticalFlagResult
    legal_escalation: CriticalFlagResult
    hostility_abuse: CriticalFlagResult
    language: Language
    language_confidence: float
    triggered_rules: tuple[str, ...] = ()
    pii_types_detected: tuple[PiiType, ...] = ()
    decision_reasons: tuple[str, ...] = ()
    input_truncated: bool = False
    team_needs_confirmation: bool = False
    inference_backend: str | None = None
    input_tokens: int = 0
    effective_tokens: int = 0
    max_input_tokens: int = 0
    hygiene_applied: tuple[str, ...] = ()
    latency: LatencyBreakdown = field(
        default_factory=lambda: LatencyBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, False)
    )
    fallback_note: str | None = None

    def __post_init__(self) -> None:
        _check_prob("top_margin", self.top_margin)
        _check_prob("priority_score", self.priority_score)
        _check_prob("language_confidence", self.language_confidence)
        if not self.team_ranking:
            raise DomainValidationError("team_ranking must not be empty.")
