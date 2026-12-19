"""Unit tests for BoundedDecisionCache and HybridTicketRouter orchestrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from mmBert_router.core.backend import QueueFullError
from mmBert_router.core.cache import BoundedDecisionCache, compute_cache_key
from mmBert_router.core.domain import DecisionStage, ExecutionMode, RoutingStatus
from mmBert_router.core.policy import load_routing_policy
from mmBert_router.core.router import HybridTicketRouter
from mmBert_router.core.stub_backend import StubInferenceBackend

POLICY = load_routing_policy(Path(__file__).resolve().parents[2] / "config" / "routing_policy.json")


async def test_router_stage1_skips_backend() -> None:
    backend = StubInferenceBackend()
    router = HybridTicketRouter(policy=POLICY, backend=backend)

    dec = await router.triage("Voici une mise en demeure formelle de notre avocat.")
    assert dec.stage == DecisionStage.STAGE_1_DETERMINISTIC
    assert dec.status == RoutingStatus.PRIORITY_ESCALATION
    assert backend.call_count == 0


async def test_router_cache_hit_and_bypass() -> None:
    backend = StubInferenceBackend()
    router = HybridTicketRouter(policy=POLICY, backend=backend)

    d1 = await router.triage("Ma facture FAC-123 comporte une erreur de montant.")
    assert d1.latency.cache_hit is False
    assert backend.call_count == 1

    d2 = await router.triage("Ma facture FAC-123 comporte une erreur de montant.")
    assert d2.latency.cache_hit is True
    assert backend.call_count == 1

    d3 = await router.triage(
        "Ma facture FAC-123 comporte une erreur de montant.", bypass_cache=True
    )
    assert d3.latency.cache_hit is False
    assert backend.call_count == 2


def test_cache_lru_eviction_ttl_and_version_isolation() -> None:
    now = [100.0]
    cache = BoundedDecisionCache(max_entries=2, ttl_seconds=60.0, clock=lambda: now[0])

    k1 = compute_cache_key("ticket", policy_version="1.0.0", model_version="v1")
    k2 = compute_cache_key("ticket", policy_version="1.1.0", model_version="v1")
    assert k1 != k2

    # Create dummy decision via sync helper? Build directly with minimal stub
    from mmBert_router.core.domain import (
        CriticalFlagResult,
        Language,
        Priority,
        Team,
        TeamProbabilityEntry,
        TriageDecision,
    )

    dummy = TriageDecision(
        request_id="id",
        model_version="v1",
        policy_version="1.0.0",
        status=RoutingStatus.AUTO_ROUTE,
        degraded_mode=False,
        stage=DecisionStage.STAGE_2_MMBERT_NEURAL,
        primary_team=Team.FACTURATION,
        team_ranking=(TeamProbabilityEntry(Team.FACTURATION, 0.9),),
        top_margin=0.8,
        priority=Priority.P3,
        priority_score=0.4,
        churn_risk=CriticalFlagResult(False, 0.05),
        legal_escalation=CriticalFlagResult(False, 0.02),
        hostility_abuse=CriticalFlagResult(False, 0.02),
        language=Language.FR,
        language_confidence=0.95,
    )

    cache.set("a", dummy)
    cache.set("b", dummy)
    cache.get("a")  # refresh LRU order
    cache.set("c", dummy)  # should evict "b"
    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("a") is not None

    now[0] += 61.0
    assert cache.get("a") is None


async def test_router_backend_failure_with_and_without_fallback() -> None:
    backend = StubInferenceBackend(fail_with=QueueFullError("Queue saturated"))
    router = HybridTicketRouter(policy=POLICY, backend=backend)

    with pytest.raises(QueueFullError):
        await router.triage("Question sur ma facture.")

    fb_dec = await router.triage(
        "Question sur ma facture.",
        execution_mode=ExecutionMode.DETERMINISTIC_FALLBACK_ALLOWED,
    )
    assert fb_dec.degraded_mode is True
    assert fb_dec.stage == DecisionStage.STAGE_1_FALLBACK
    assert fb_dec.status == RoutingStatus.HUMAN_TRIAGE
