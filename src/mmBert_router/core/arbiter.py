"""Stage 3: Deterministic multi-head arbitration, confidence gating, and escalation."""

from __future__ import annotations

from mmBert_router.core.domain import (
    CriticalFlagResult,
    DecisionStage,
    Language,
    LatencyBreakdown,
    ModelPrediction,
    NormalizedTicket,
    Priority,
    RoutingStatus,
    Team,
    TeamProbabilityEntry,
    TriageDecision,
)
from mmBert_router.core.policy import RoutingPolicy


def map_priority(score: float, policy: RoutingPolicy) -> Priority:
    """Map an ordinal priority score in [0, 1] to P4..P1 using strictly increasing thresholds."""
    pt = policy.priority_thresholds
    if score >= pt.p1_min:
        return Priority.P1
    if score >= pt.p2_min:
        return Priority.P2
    if score >= pt.p3_min:
        return Priority.P3
    return Priority.P4


def rank_teams(team_probs: dict[Team, float]) -> tuple[tuple[TeamProbabilityEntry, ...], float]:
    """Sort teams deterministically by probability descending then enum value ascending."""
    ranked = sorted(
        (
            TeamProbabilityEntry(team=team, probability=round(float(prob), 6))
            for team, prob in team_probs.items()
        ),
        key=lambda e: (-e.probability, e.team.value),
    )
    top1 = ranked[0].probability
    top2 = ranked[1].probability if len(ranked) > 1 else 0.0
    margin = round(max(0.0, top1 - top2), 6)
    return tuple(ranked), margin


def select_language(language_probs: dict[Language, float]) -> tuple[Language, float]:
    """Select the most probable language deterministically."""
    ranked = sorted(
        language_probs.items(),
        key=lambda item: (-float(item[1]), item[0].value),
    )
    return ranked[0][0], round(float(ranked[0][1]), 6)


def arbitrate_decision(
    *,
    request_id: str,
    ticket: NormalizedTicket,
    prediction: ModelPrediction,
    model_version: str,
    policy: RoutingPolicy,
    stage1_ms: float,
    queue_wait_ms: float,
    stage2_ms: float,
    stage3_ms: float = 0.0,
    stage: DecisionStage = DecisionStage.STAGE_2_MMBERT_NEURAL,
    inference_backend: str | None = None,
) -> TriageDecision:
    """Apply the versioned arbitration tree to combine Stage 2 probabilities."""
    reasons: list[str] = []
    triggered_rules: list[str] = []

    team_ranking, top_margin = rank_teams(prediction.team_probs)
    top_team_entry = team_ranking[0]
    primary_team = top_team_entry.team
    top_prob = top_team_entry.probability

    churn_active = prediction.churn_risk_prob >= policy.flag_thresholds.churn_risk
    legal_active = prediction.legal_escalation_prob >= policy.flag_thresholds.legal_escalation
    hostility_active = prediction.hostility_abuse_prob >= policy.flag_thresholds.hostility_abuse

    priority = map_priority(prediction.priority_score, policy)

    # Arbitration primacy: confirmed legal escalation overrides commercial/billing/other
    legal_override = False
    if legal_active and primary_team != Team.LITIGE_JURIDIQUE:
        primary_team = Team.LITIGE_JURIDIQUE
        legal_override = True
        triggered_rules.append("ARBITER_LEGAL_PRIMACY")
        reasons.append(f"legal_escalation_override:{top_team_entry.team.value}->litige_juridique")

    # Elevate priority for critical legal escalation if predicted too low
    if legal_active and priority in {Priority.P3, Priority.P4}:
        priority = Priority.P2
        triggered_rules.append("ARBITER_LEGAL_PRIORITY_FLOOR")
        reasons.append("legal_escalation_priority_floor:P2")

    language, language_conf = select_language(prediction.language_probs)
    if language_conf < policy.min_language_confidence:
        reasons.append(
            f"low_language_confidence:{language_conf:.2f}<{policy.min_language_confidence:.2f}"
        )

    # Evaluate team confidence orthogonally to urgency/escalation
    team_threshold = policy.team_confidence_thresholds[primary_team]
    confidence_ok = top_prob >= team_threshold
    margin_ok = top_margin >= policy.min_top_margin

    # Check escalation conditions
    escalation_reasons: list[str] = []
    if policy.escalate_on_p1 and priority == Priority.P1:
        escalation_reasons.append("priority_p1")
    if policy.escalate_on_legal and legal_active:
        escalation_reasons.append("legal_escalation")
    if policy.escalate_on_hostility and hostility_active:
        escalation_reasons.append("hostility_abuse")
    # Critical security incident requires BOTH P1 AND confident securite_rgpd routing
    if (
        policy.escalate_on_critical_security
        and primary_team == Team.SECURITE_RGPD
        and priority == Priority.P1
        and confidence_ok
    ):
        escalation_reasons.append("critical_security_incident")

    team_needs_confirmation = False
    if escalation_reasons:
        status = RoutingStatus.PRIORITY_ESCALATION
        triggered_rules.append("ARBITER_PRIORITY_ESCALATION")
        reasons.extend(f"escalate:{r}" for r in escalation_reasons)
        if not legal_override and not (confidence_ok and margin_ok):
            team_needs_confirmation = True
            reasons.append("team_needs_human_confirmation")
            if len(team_ranking) > 1:
                reasons.append(
                    f"top2_candidates:{team_ranking[0].team.value},{team_ranking[1].team.value}"
                )
    elif confidence_ok and margin_ok:
        status = RoutingStatus.AUTO_ROUTE
        reasons.append(
            f"auto_route_ok:prob={top_prob:.3f}>={team_threshold:.2f},margin={top_margin:.3f}>={policy.min_top_margin:.2f}"
        )
    else:
        status = RoutingStatus.HUMAN_TRIAGE
        team_needs_confirmation = True
        triggered_rules.append("ARBITER_GRAY_ZONE_ABSTENTION")
        if not confidence_ok:
            reasons.append(f"low_team_confidence:{top_prob:.3f}<{team_threshold:.2f}")
        if not margin_ok:
            reasons.append(f"low_top_margin:{top_margin:.3f}<{policy.min_top_margin:.2f}")
        if len(team_ranking) > 1:
            reasons.append(
                f"top2_candidates:{team_ranking[0].team.value},{team_ranking[1].team.value}"
            )

    total_ms = round(stage1_ms + queue_wait_ms + stage2_ms + stage3_ms, 3)

    return TriageDecision(
        request_id=request_id,
        model_version=model_version,
        policy_version=policy.policy_version,
        status=status,
        degraded_mode=False,
        stage=stage,
        primary_team=primary_team,
        team_ranking=team_ranking,
        top_margin=top_margin,
        priority=priority,
        priority_score=round(float(prediction.priority_score), 6),
        churn_risk=CriticalFlagResult(
            active=churn_active, probability=round(float(prediction.churn_risk_prob), 6)
        ),
        legal_escalation=CriticalFlagResult(
            active=legal_active, probability=round(float(prediction.legal_escalation_prob), 6)
        ),
        hostility_abuse=CriticalFlagResult(
            active=hostility_active, probability=round(float(prediction.hostility_abuse_prob), 6)
        ),
        language=language,
        language_confidence=language_conf,
        triggered_rules=tuple(triggered_rules),
        pii_types_detected=ticket.detected_pii_types,
        decision_reasons=tuple(reasons),
        input_truncated=ticket.input_truncated,
        team_needs_confirmation=team_needs_confirmation,
        inference_backend=inference_backend,
        latency=LatencyBreakdown(
            stage1_ms=round(stage1_ms, 3),
            queue_wait_ms=round(queue_wait_ms, 3),
            stage2_ms=round(stage2_ms, 3),
            stage3_ms=round(stage3_ms, 3),
            total_ms=total_ms,
            cache_hit=False,
        ),
    )
