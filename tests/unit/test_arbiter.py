"""Unit tests for Stage 3 deterministic arbitration, confidence gating, and escalations."""

from __future__ import annotations

from pathlib import Path

from mmBert_router.core.arbiter import arbitrate_decision
from mmBert_router.core.domain import (
    ALL_TEAMS,
    Language,
    ModelPrediction,
    Priority,
    RoutingStatus,
    Team,
)
from mmBert_router.core.normalizer import preprocess_ticket
from mmBert_router.core.policy import load_routing_policy

POLICY = load_routing_policy(Path(__file__).resolve().parents[2] / "config" / "routing_policy.json")


def _pred(
    team_probs: dict[Team, float],
    *,
    priority_score: float = 0.45,
    churn: float = 0.05,
    legal: float = 0.02,
    hostility: float = 0.02,
    lang: dict[Language, float] | None = None,
) -> ModelPrediction:
    return ModelPrediction(
        team_probs=team_probs,
        priority_score=priority_score,
        churn_risk_prob=churn,
        legal_escalation_prob=legal,
        hostility_abuse_prob=hostility,
        language_probs=lang or {Language.FR: 0.95, Language.EN: 0.05},
    )


def _dist(overrides: dict[Team, float]) -> dict[Team, float]:
    out = {t: 0.0 for t in ALL_TEAMS}
    out.update(overrides)
    rem = round(1.0 - sum(out.values()), 6)
    if rem > 0:
        out[Team.AUTRE] = round(out[Team.AUTRE] + rem, 6)
    return out


def test_auto_route_clear_winner() -> None:
    ticket = preprocess_ticket("Question facture standard.")
    dec = arbitrate_decision(
        request_id="r1",
        ticket=ticket,
        prediction=_pred(_dist({Team.FACTURATION: 0.91, Team.SUPPORT_TECHNIQUE: 0.04})),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=150.0,
    )
    assert dec.status == RoutingStatus.AUTO_ROUTE
    assert dec.primary_team == Team.FACTURATION
    assert dec.priority == Priority.P3
    assert dec.top_margin >= 0.85


def test_gray_zone_low_margin_and_exact_tie() -> None:
    ticket = preprocess_ticket("Problème ambigu.")
    dec = arbitrate_decision(
        request_id="r2",
        ticket=ticket,
        prediction=_pred(_dist({Team.FACTURATION: 0.52, Team.SUPPORT_TECHNIQUE: 0.43})),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert dec.status == RoutingStatus.HUMAN_TRIAGE
    assert "ARBITER_GRAY_ZONE_ABSTENTION" in dec.triggered_rules

    # Exact tie must be deterministic and HUMAN_TRIAGE
    tie_dec = arbitrate_decision(
        request_id="r-tie",
        ticket=ticket,
        prediction=_pred(_dist({Team.FACTURATION: 0.45, Team.SUPPORT_TECHNIQUE: 0.45})),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert tie_dec.status == RoutingStatus.HUMAN_TRIAGE
    assert tie_dec.top_margin == 0.0
    assert tie_dec.primary_team == Team.FACTURATION  # alphabetical tie-breaker


def test_escalations_p1_hostility_and_legal_primacy() -> None:
    ticket = preprocess_ticket("Ticket critique.")

    p1_dec = arbitrate_decision(
        request_id="r-p1",
        ticket=ticket,
        prediction=_pred(
            _dist({Team.SUPPORT_TECHNIQUE: 0.88, Team.FACTURATION: 0.04}),
            priority_score=0.90,
        ),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert p1_dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert p1_dec.priority == Priority.P1

    hostile_dec = arbitrate_decision(
        request_id="r-host",
        ticket=ticket,
        prediction=_pred(
            _dist({Team.FACTURATION: 0.85, Team.COMMERCIAL: 0.05}),
            hostility=0.82,
        ),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert hostile_dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert hostile_dec.hostility_abuse.active is True

    legal_dec = arbitrate_decision(
        request_id="r-leg",
        ticket=ticket,
        prediction=_pred(
            _dist({Team.COMMERCIAL: 0.85, Team.FACTURATION: 0.05}),
            priority_score=0.20,
            legal=0.90,
            churn=0.80,
            hostility=0.75,
        ),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert legal_dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert legal_dec.primary_team == Team.LITIGE_JURIDIQUE
    assert legal_dec.priority == Priority.P2
    assert legal_dec.churn_risk.active is True
    assert legal_dec.legal_escalation.active is True
    assert legal_dec.hostility_abuse.active is True


def test_boundary_thresholds_and_low_language_confidence() -> None:
    ticket = preprocess_ticket("Texte frontière.")
    dec = arbitrate_decision(
        request_id="r-bound",
        ticket=ticket,
        prediction=_pred(
            _dist({Team.FACTURATION: 0.65, Team.SUPPORT_TECHNIQUE: 0.25}),
            priority_score=0.80,
            lang={Language.FR: 0.40, Language.EN: 0.35, Language.ES: 0.25},
        ),
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=100.0,
    )
    assert dec.priority == Priority.P1
    assert any("low_language_confidence" in r for r in dec.decision_reasons)


def test_uncertain_security_p1_does_not_trigger_critical_security_incident() -> None:
    """Reproduces 'j'ai une erreur au paiement': P1 with securite_rgpd=0.471 (< 0.60 threshold)."""
    ticket = preprocess_ticket("j'ai une erreur au paiement")
    dec = arbitrate_decision(
        request_id="r-pay",
        ticket=ticket,
        prediction=_pred(
            _dist(
                {
                    Team.SECURITE_RGPD: 0.471,
                    Team.SUPPORT_TECHNIQUE: 0.226,
                    Team.FACTURATION: 0.173,
                    Team.COMMERCIAL: 0.05,
                    Team.LITIGE_JURIDIQUE: 0.04,
                }
            ),
            priority_score=0.88,
        ),
        model_version="v2.0.0",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=80.0,
    )
    assert dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert "escalate:priority_p1" in dec.decision_reasons
    assert "escalate:critical_security_incident" not in dec.decision_reasons
    assert dec.team_needs_confirmation is True
    assert "team_needs_human_confirmation" in dec.decision_reasons
    assert "top2_candidates:securite_rgpd,support_technique" in dec.decision_reasons


def test_confident_security_p1_triggers_critical_security_incident() -> None:
    ticket = preprocess_ticket("Compromission active du compte admin.")
    dec = arbitrate_decision(
        request_id="r-sec",
        ticket=ticket,
        prediction=_pred(
            _dist({Team.SECURITE_RGPD: 0.88, Team.SUPPORT_TECHNIQUE: 0.06}),
            priority_score=0.92,
        ),
        model_version="v2.0.0",
        policy=POLICY,
        stage1_ms=0.1,
        queue_wait_ms=0.0,
        stage2_ms=80.0,
    )
    assert dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert "escalate:critical_security_incident" in dec.decision_reasons
    assert dec.team_needs_confirmation is False
