"""Unit tests for shared postprocess.py and concurrency.py."""

from __future__ import annotations

import asyncio
import math
import time

import pytest

from mmBert_router.core.backend import InferenceError, InferenceTimeoutError, QueueFullError
from mmBert_router.core.domain import Team
from mmBert_router.infra.concurrency import BoundedAsyncExecutor, CircuitBreaker
from mmBert_router.infra.postprocess import (
    logits_to_prediction,
    sigmoid_with_temperature,
    softmax_with_temperature,
)


def test_postprocess_exact_calibration_and_priority() -> None:
    pred = logits_to_prediction(
        team_logits=[3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        priority_logits=[4.0, 0.0, 0.0, 0.0],
        flag_logits=[1.0, -1.0, 0.0],
        lang_logits=[5.0, 0.0, 0.0, 0.0],
        temperatures={
            "team": 1.0,
            "priority": 1.0,
            "churn_risk": 2.0,
            "legal_escalation": 0.5,
            "hostility_abuse": 1.0,
            "language": 1.0,
        },
    )
    assert pred.team_probs[Team.FACTURATION] > 0.75
    assert pred.priority_score > 0.85
    assert math.isclose(pred.churn_risk_prob, sigmoid_with_temperature(1.0, 2.0), abs_tol=1e-5)
    assert math.isclose(
        pred.legal_escalation_prob, sigmoid_with_temperature(-1.0, 0.5), abs_tol=1e-5
    )
    assert math.isclose(pred.hostility_abuse_prob, 0.5, abs_tol=1e-5)


def test_postprocess_rejects_bad_inputs() -> None:
    with pytest.raises(InferenceError, match="Non-finite"):
        softmax_with_temperature([float("nan"), 1.0])
    with pytest.raises(InferenceError, match="Invalid temperature"):
        softmax_with_temperature([1.0, 0.0], temperature=0.0)
    with pytest.raises(InferenceError, match="Expected 6 team logits"):
        logits_to_prediction(
            team_logits=[1.0, 2.0, 3.0, 4.0, 5.0],
            priority_logits=[1.0, 0.0, 0.0, 0.0],
            flag_logits=[0.0, 0.0, 0.0],
            lang_logits=[1.0, 0.0, 0.0, 0.0],
        )


async def test_bounded_executor_atomic_admission_and_timeout() -> None:
    ex = BoundedAsyncExecutor(
        max_concurrent=1, max_queue_depth=4, queue_wait_timeout_ms=3000, inference_timeout_ms=2000
    )

    def slow() -> int:
        time.sleep(0.12)
        return 42

    results = await asyncio.gather(*[ex.run(slow) for _ in range(15)], return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    shed = [r for r in results if isinstance(r, QueueFullError)]
    assert len(ok) == 5
    assert len(shed) == 10
    ex.shutdown(wait=True)

    ex_to = BoundedAsyncExecutor(
        max_concurrent=1, max_queue_depth=1, inference_timeout_ms=80, circuit_breaker_threshold=2
    )
    with pytest.raises(InferenceTimeoutError):
        await ex_to.run(lambda: time.sleep(0.25))
    ex_to.shutdown(wait=True)


def test_circuit_breaker_reopens_after_cooldown() -> None:
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=2, cooldown_s=10.0, clock=lambda: now[0])
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "OPEN"
    now[0] = 11.0
    assert cb.state == "HALF_OPEN"
    cb.record_success()
    assert cb.state == "CLOSED"
