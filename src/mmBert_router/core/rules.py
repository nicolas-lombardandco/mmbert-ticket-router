"""Stage 1B: High-precision deterministic guardrails with anti-false-positive filters."""

from __future__ import annotations

import re

from mmBert_router.core.domain import (
    CriticalFlagResult,
    DecisionStage,
    DeterministicRuleHit,
    Language,
    LatencyBreakdown,
    NormalizedTicket,
    Priority,
    RoutingStatus,
    Team,
    TeamProbabilityEntry,
    TriageDecision,
)
from mmBert_router.core.policy import RoutingPolicy

# Anti-false-positive patterns: benign technical/commercial contexts that must ALWAYS go to Stage 2
_NEGATIVE_CONTEXT_RE = re.compile(
    r"(?:"
    r"tuer le processus|kill process|kill -9|terminer le processus"
    r"|attaque de charge|test de charge|load test|pentest|test d'intrusion"
    r"|dpa standard|accord de traitement.*avant[- ]vente|signer.*dpa|cgv.*devis"
    r"|travail au noir.*interdit"
    r"|quitt[eé] notre ancien fournisseur"
    r"|environnement de recette|préproduction|preproduction|staging"
    r")",
    re.IGNORECASE,
)

# High-certainty Stage 1B short-circuit rules (near-100% precision)
_RULE_LEGAL_NOTICE_RE = re.compile(
    r"(?:"
    r"\bmise en demeure\b"
    r"|\bassignation en justice\b"
    r"|\bhuissier de justice\b"
    r"|\bformal legal notice\b"
    r"|\bcease and desist\b"
    r"|\brequerimiento legal formal\b"
    r"|\bdemanda judicial\b"
    r"|إنذار قانوني رسمي"
    r")",
    re.IGNORECASE,
)

_RULE_ACTIVE_BREACH_RE = re.compile(
    r"(?:"
    r"\baccès administrateur non autorisé en cours\b"
    r"|\bfuite de données active\b"
    r"|\bcompromission de compte admin\b"
    r"|\bactive data breach\b"
    r"|\bunauthorized admin access\b"
    r"|\bbrecha de datos activa\b"
    r"|تسريب بيانات نشط"
    r")",
    re.IGNORECASE,
)

_RULE_GDPR_ARTICLE_RE = re.compile(
    r"(?:"
    r"\barticle 1[57]\b.{0,40}\brgpd\b"
    r"|\brgpd\b.{0,40}\barticle 1[57]\b"
    r"|\bdroit [àa] l'effacement\b.{0,40}\brgpd\b"
    r"|\bgdpr\b.{0,40}\barticle 1[57]\b"
    r"|\bright to erasure\b.{0,40}\bgdpr\b"
    r"|\bderecho de supresi[óo]n\b.{0,40}\brgpd\b"
    r")",
    re.IGNORECASE,
)

# Lightweight keywords used ONLY in Stage 1 degraded fallback mode
_FALLBACK_SECURITY_RE = re.compile(
    r"\b(rgpd|gdpr|pirat|fuite|intrusion|phishing|breach|mot de passe compromis)\b", re.IGNORECASE
)
_FALLBACK_LEGAL_RE = re.compile(
    r"\b(avocat|tribunal|litige|lawyer|lawsuit|abogado|contentieux|plainte officielle)\b",
    re.IGNORECASE,
)
_FALLBACK_BILLING_RE = re.compile(
    r"\b(facture|prélèvement|remboursement|invoice|billing|refund|factura|sepa|iban)\b",
    re.IGNORECASE,
)
_FALLBACK_TECH_RE = re.compile(
    r"\b(bug|erreur|panne|crash|api|timeout|500|502|outage|server|serveur)\b", re.IGNORECASE
)
_FALLBACK_SALES_RE = re.compile(
    r"\b(devis|tarif|offre|demo|démo|quote|pricing|licences|abonnement entreprise)\b", re.IGNORECASE
)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


_FR_WORDS_RE = re.compile(
    r"\b(bonjour|merci|nous|vous|notre|votre|pour|avec|dans|depuis|sur|est|les|des|une|que|qui|pas)\b",
    re.IGNORECASE,
)
_EN_WORDS_RE = re.compile(
    r"\b(hello|please|thank|invoice|refund|lawyer|breach|the|our|your|with|from|this|that|is|are|not)\b",
    re.IGNORECASE,
)
_ES_WORDS_RE = re.compile(
    r"\b(hola|gracias|por favor|factura|urgente|derecho|nuestro|nuestra|"
    r"reembolso|con|para|que|los|las|una)\b",
    re.IGNORECASE,
)


def _detect_language_heuristic(text: str) -> Language:
    if _ARABIC_RE.search(text):
        return Language.AR
    fr_score = len(_FR_WORDS_RE.findall(text))
    en_score = len(_EN_WORDS_RE.findall(text))
    es_score = len(_ES_WORDS_RE.findall(text))
    scores = [(fr_score, Language.FR), (en_score, Language.EN), (es_score, Language.ES)]
    scores.sort(key=lambda item: (-item[0], item[1].value))
    if scores[0][0] == 0:
        return Language.FR
    return scores[0][1]


def evaluate_stage1_rules(text: str) -> DeterministicRuleHit | None:
    """Evaluate high-certainty deterministic short-circuit rules.

    Returns a DeterministicRuleHit if and only if a rule fires with high precision.
    Always defers to Stage 2 on benign technical/commercial traps.
    """
    if not text:
        return None

    # Critical legal notice ALWAYS takes precedence over commercial framing
    if _RULE_LEGAL_NOTICE_RE.search(text):
        return DeterministicRuleHit(
            rule_id="DET_LEGAL_FORMAL_NOTICE",
            team=Team.LITIGE_JURIDIQUE,
            priority=Priority.P1,
            short_circuit=True,
            legal_escalation=True,
            reason="Explicit formal legal notice detected.",
        )

    # Active security breach short-circuit (unless explicitly a load test / staging context)
    if _RULE_ACTIVE_BREACH_RE.search(text) and not _NEGATIVE_CONTEXT_RE.search(text):
        return DeterministicRuleHit(
            rule_id="DET_SEC_ACTIVE_BREACH",
            team=Team.SECURITE_RGPD,
            priority=Priority.P1,
            short_circuit=True,
            reason="Explicit active security breach or unauthorized admin access detected.",
        )

    # Explicit GDPR article 15/17 request (unless explicitly pre-sales DPA/CGV)
    if _RULE_GDPR_ARTICLE_RE.search(text) and not _NEGATIVE_CONTEXT_RE.search(text):
        return DeterministicRuleHit(
            rule_id="DET_GDPR_ARTICLE_15_17",
            team=Team.SECURITE_RGPD,
            priority=Priority.P2,
            short_circuit=True,
            reason="Explicit GDPR Article 15/17 statutory request detected.",
        )

    return None


def _build_deterministic_ranking(selected: Team) -> tuple[TeamProbabilityEntry, ...]:
    entries = [
        TeamProbabilityEntry(team=t, probability=0.95 if t == selected else 0.01) for t in Team
    ]
    entries.sort(key=lambda e: (-e.probability, e.team.value))
    return tuple(entries)


def build_stage1_decision(
    *,
    request_id: str,
    ticket: NormalizedTicket,
    hit: DeterministicRuleHit,
    model_version: str,
    policy: RoutingPolicy,
    stage1_ms: float,
) -> TriageDecision:
    """Convert a high-certainty Stage 1B rule hit into a TriageDecision."""
    is_escalation = (
        (policy.escalate_on_p1 and hit.priority == Priority.P1)
        or (policy.escalate_on_legal and hit.legal_escalation)
        or (policy.escalate_on_hostility and hit.hostility_abuse)
        or (
            policy.escalate_on_critical_security
            and hit.team == Team.SECURITE_RGPD
            and hit.priority == Priority.P1
        )
    )
    status = RoutingStatus.PRIORITY_ESCALATION if is_escalation else RoutingStatus.AUTO_ROUTE
    priority_score = {
        Priority.P1: 0.95,
        Priority.P2: 0.72,
        Priority.P3: 0.45,
        Priority.P4: 0.15,
    }[hit.priority]
    lang = _detect_language_heuristic(ticket.cleaned_text)

    return TriageDecision(
        request_id=request_id,
        model_version=model_version,
        policy_version=policy.policy_version,
        status=status,
        degraded_mode=False,
        stage=DecisionStage.STAGE_1_DETERMINISTIC,
        primary_team=hit.team,
        team_ranking=_build_deterministic_ranking(hit.team),
        top_margin=0.94,
        priority=hit.priority,
        priority_score=priority_score,
        churn_risk=CriticalFlagResult(
            active=hit.churn_risk, probability=0.90 if hit.churn_risk else 0.02
        ),
        legal_escalation=CriticalFlagResult(
            active=hit.legal_escalation, probability=0.97 if hit.legal_escalation else 0.02
        ),
        hostility_abuse=CriticalFlagResult(
            active=hit.hostility_abuse, probability=0.90 if hit.hostility_abuse else 0.02
        ),
        language=lang,
        language_confidence=0.90,
        triggered_rules=(hit.rule_id,),
        pii_types_detected=ticket.detected_pii_types,
        decision_reasons=(f"stage1_short_circuit:{hit.rule_id}", hit.reason),
        input_truncated=ticket.input_truncated,
        latency=LatencyBreakdown(
            stage1_ms=round(stage1_ms, 3),
            queue_wait_ms=0.0,
            stage2_ms=0.0,
            stage3_ms=0.0,
            total_ms=round(stage1_ms, 3),
            cache_hit=False,
        ),
    )


def build_stage1_fallback_decision(
    *,
    request_id: str,
    ticket: NormalizedTicket,
    model_version: str,
    policy: RoutingPolicy,
    stage1_ms: float,
    queue_wait_ms: float,
    fallback_note: str,
) -> TriageDecision:
    """Degraded deterministic fallback used ONLY when explicitly permitted by caller.

    Never returns AUTO_ROUTE — always routes ambiguous/fallback cases to HUMAN_TRIAGE
    (or PRIORITY_ESCALATION for explicit critical signals) with degraded_mode=True.
    """
    text = ticket.cleaned_text
    triggered: list[str] = ["FALLBACK_DETERMINISTIC_MODE"]
    legal = False
    priority = Priority.P3

    hit = evaluate_stage1_rules(text)
    if hit is not None:
        team = hit.team
        priority = hit.priority
        legal = hit.legal_escalation
        triggered.append(hit.rule_id)
        status = (
            RoutingStatus.PRIORITY_ESCALATION
            if (priority == Priority.P1 or legal)
            else RoutingStatus.HUMAN_TRIAGE
        )
        score = 0.92 if priority == Priority.P1 else 0.65
    elif _FALLBACK_LEGAL_RE.search(text):
        team = Team.LITIGE_JURIDIQUE
        priority = Priority.P2
        legal = True
        triggered.append("FALLBACK_KW_LEGAL")
        status = RoutingStatus.PRIORITY_ESCALATION
        score = 0.72
    elif _FALLBACK_SECURITY_RE.search(text):
        team = Team.SECURITE_RGPD
        priority = Priority.P2
        triggered.append("FALLBACK_KW_SECURITY")
        status = RoutingStatus.HUMAN_TRIAGE
        score = 0.68
    elif _FALLBACK_BILLING_RE.search(text):
        team = Team.FACTURATION
        triggered.append("FALLBACK_KW_BILLING")
        status = RoutingStatus.HUMAN_TRIAGE
        score = 0.45
    elif _FALLBACK_TECH_RE.search(text):
        team = Team.SUPPORT_TECHNIQUE
        triggered.append("FALLBACK_KW_TECH")
        status = RoutingStatus.HUMAN_TRIAGE
        score = 0.45
    elif _FALLBACK_SALES_RE.search(text):
        team = Team.COMMERCIAL
        triggered.append("FALLBACK_KW_SALES")
        status = RoutingStatus.HUMAN_TRIAGE
        score = 0.35
    else:
        team = Team.AUTRE
        triggered.append("FALLBACK_UNCLASSIFIED")
        status = RoutingStatus.HUMAN_TRIAGE
        score = 0.40

    lang = _detect_language_heuristic(text)
    ranking = _build_deterministic_ranking(team)
    total_ms = round(stage1_ms + queue_wait_ms, 3)

    return TriageDecision(
        request_id=request_id,
        model_version=model_version,
        policy_version=policy.policy_version,
        status=status,
        degraded_mode=True,
        stage=DecisionStage.STAGE_1_FALLBACK,
        primary_team=team,
        team_ranking=ranking,
        top_margin=0.0,
        priority=priority,
        priority_score=score,
        churn_risk=CriticalFlagResult(active=False, probability=0.0),
        legal_escalation=CriticalFlagResult(active=legal, probability=0.75 if legal else 0.0),
        hostility_abuse=CriticalFlagResult(active=False, probability=0.0),
        language=lang,
        language_confidence=0.50,
        triggered_rules=tuple(triggered),
        pii_types_detected=ticket.detected_pii_types,
        decision_reasons=("degraded_fallback_active", fallback_note),
        input_truncated=ticket.input_truncated,
        latency=LatencyBreakdown(
            stage1_ms=round(stage1_ms, 3),
            queue_wait_ms=round(queue_wait_ms, 3),
            stage2_ms=0.0,
            stage3_ms=0.0,
            total_ms=total_ms,
            cache_hit=False,
        ),
        fallback_note=fallback_note,
    )
