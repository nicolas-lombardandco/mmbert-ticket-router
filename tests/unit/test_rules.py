"""Unit tests for Stage 1B deterministic rules and anti-false-positive filters."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mmBert_router.core.domain import DecisionStage, Priority, RoutingStatus, Team
from mmBert_router.core.normalizer import preprocess_ticket
from mmBert_router.core.policy import load_routing_policy
from mmBert_router.core.rules import (
    build_stage1_decision,
    build_stage1_fallback_decision,
    evaluate_stage1_rules,
)

POLICY = load_routing_policy(Path(__file__).resolve().parents[2] / "config" / "routing_policy.json")


def test_stage1_happy_paths() -> None:
    hit_gdpr = evaluate_stage1_rules(
        "Je souhaite exercer mon droit à l'effacement prévu par l'article 17 du RGPD."
    )
    assert hit_gdpr is not None
    assert hit_gdpr.team == Team.SECURITE_RGPD
    assert hit_gdpr.priority == Priority.P2
    assert hit_gdpr.short_circuit is True

    hit_legal = evaluate_stage1_rules(
        "Bonjour, merci pour le devis. Par ailleurs, voici une mise en demeure formelle de notre avocat."
    )
    assert hit_legal is not None
    assert hit_legal.team == Team.LITIGE_JURIDIQUE
    assert hit_legal.priority == Priority.P1
    assert hit_legal.legal_escalation is True

    ticket = preprocess_ticket("Mise en demeure formelle.")
    dec = build_stage1_decision(
        request_id="req-1",
        ticket=ticket,
        hit=hit_legal,
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.2,
    )
    assert dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert dec.stage == DecisionStage.STAGE_1_DETERMINISTIC

    hit_breach = evaluate_stage1_rules(
        "Alerte : nous constatons un accès administrateur non autorisé en cours sur la production."
    )
    assert hit_breach is not None
    assert hit_breach.team == Team.SECURITE_RGPD
    assert hit_breach.priority == Priority.P1


@pytest.mark.parametrize(
    "trap_text",
    [
        "Merci de tuer le processus bloqué sur le serveur.",
        "Nous lançons une attaque de charge sur l'environnement de recette.",
        "Pouvez-vous nous transmettre votre DPA standard et vos CGV avant la signature du devis ?",
        "Le travail au noir est interdit sur notre plateforme.",
        "Nous avons quitté notre ancien fournisseur pour vous rejoindre.",
        "Bonjour, ma facture du mois dernier présente un écart de 20 euros.",
    ],
)
def test_stage1_hard_negatives_never_short_circuit(trap_text: str) -> None:
    assert evaluate_stage1_rules(trap_text) is None


def test_stage1_fallback_never_auto_routes_vague_text() -> None:
    ticket = preprocess_ticket("ça ne marche plus")
    dec = build_stage1_fallback_decision(
        request_id="req-fb",
        ticket=ticket,
        model_version="v1",
        policy=POLICY,
        stage1_ms=0.2,
        queue_wait_ms=10.0,
        fallback_note="stage2_unavailable:QueueFullError",
    )
    assert dec.degraded_mode is True
    assert dec.stage == DecisionStage.STAGE_1_FALLBACK
    assert dec.status == RoutingStatus.HUMAN_TRIAGE


def test_stage1_performance_under_1ms() -> None:
    sample = "Bonjour, nous rencontrons un léger décalage de facturation ce mois-ci."
    t0 = time.perf_counter()
    for _ in range(1000):
        evaluate_stage1_rules(sample)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 1000.0
    assert avg_ms < 1.0


async def test_stage1_detects_legal_notice_at_end_of_long_ticket() -> None:
    from mmBert_router.core.router import HybridTicketRouter
    from mmBert_router.core.stub_backend import StubInferenceBackend

    long_ticket = (
        ("Bonjour, nous détaillons ici le contexte technique et commercial de notre dossier. " * 45)
        + "Par la présente, notre cabinet vous adresse une mise en demeure formelle sous 8 jours."
    )
    backend = StubInferenceBackend()
    router = HybridTicketRouter(policy=POLICY, backend=backend, max_model_tokens=256)
    dec = await router.triage(long_ticket)
    assert dec.stage == DecisionStage.STAGE_1_DETERMINISTIC
    assert dec.primary_team == Team.LITIGE_JURIDIQUE
    assert dec.input_truncated is True
    assert backend.call_count == 0


def test_language_heuristic_french_with_english_error_snippet() -> None:
    from mmBert_router.core.domain import Language
    from mmBert_router.core.rules import _detect_language_heuristic

    text = "Bonjour, nous avons un souci avec notre portail pour les clients : Error: the invoice failed."
    assert _detect_language_heuristic(text) == Language.FR
