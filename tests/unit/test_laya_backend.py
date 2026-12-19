"""Unit tests for mmBertCpuInferenceBackend queue shedding, timeouts, and circuit breaker."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from mmBert_router.core.backend import (
    CircuitOpenError,
    InferenceError,
    InferenceTimeoutError,
    ModelNotReadyError,
    QueueFullError,
)
from mmBert_router.infra.mmBert_backend import CircuitBreaker, mmBertCpuInferenceBackend


def _valid_raw_output() -> dict[str, object]:
    return {
        "team_probs": {
            "facturation": 0.80,
            "support_technique": 0.05,
            "securite_rgpd": 0.04,
            "commercial": 0.04,
            "litige_juridique": 0.04,
            "autre": 0.03,
        },
        "priority_score": 0.45,
        "churn_risk_prob": 0.05,
        "legal_escalation_prob": 0.02,
        "hostility_abuse_prob": 0.02,
        "language_probs": {"fr": 0.95, "en": 0.02, "es": 0.02, "ar": 0.01},
    }


def test_circuit_breaker_lifecycle() -> None:
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=lambda: now[0])
    assert cb.state == "CLOSED"
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "CLOSED"
    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.allow_request() is False

    now[0] = 31.0
    assert cb.state == "HALF_OPEN"
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.state == "CLOSED"


async def test_mmBert_backend_missing_model_strict_fails(tmp_path: Path) -> None:
    backend = mmBertCpuInferenceBackend(
        model_dir=tmp_path / "missing",
        manifest_path=tmp_path / "missing" / "manifest.json",
        strict_model_check=True,
    )
    with pytest.raises(ModelNotReadyError):
        backend.load_and_warmup()


async def test_mmBert_backend_atomic_queue_load_shedding(tmp_path: Path) -> None:
    def slow_predict(_text: str) -> dict[str, object]:
        time.sleep(0.20)
        return _valid_raw_output()

    backend = mmBertCpuInferenceBackend(
        model_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        max_concurrent=1,
        max_queue_depth=4,
        queue_wait_timeout_ms=3000,
        inference_timeout_ms=2000,
        predict_fn=slow_predict,
    )
    backend.load_and_warmup()

    # Fire 15 concurrent requests at t=0: EXACTLY 5 (1+4) admitted, 10 shed immediately
    results = await asyncio.gather(
        *[backend.predict("Ticket charge") for _ in range(15)],
        return_exceptions=True,
    )
    queue_full = [r for r in results if isinstance(r, QueueFullError)]
    ok = [r for r in results if not isinstance(r, Exception)]
    assert len(ok) == 5
    assert len(queue_full) == 10
    backend.shutdown(wait=True)


async def test_mmBert_backend_timeout_and_circuit_open(tmp_path: Path) -> None:
    def failing_predict(text: str) -> dict[str, object]:
        if "warmup" in text.lower():
            return _valid_raw_output()
        return {"team_probs": {"facturation": float("nan")}}

    backend = mmBertCpuInferenceBackend(
        model_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        circuit_breaker_threshold=2,
        circuit_breaker_cooldown_s=60.0,
        predict_fn=failing_predict,
    )
    backend.load_and_warmup()

    with pytest.raises(InferenceError):
        await backend.predict("bad 1")
    with pytest.raises(InferenceError):
        await backend.predict("bad 2")
    with pytest.raises(CircuitOpenError):
        await backend.predict("bad 3")
    backend.shutdown(wait=True)

    def very_slow_predict(text: str) -> dict[str, object]:
        if "warmup" in text.lower():
            return _valid_raw_output()
        time.sleep(0.5)
        return _valid_raw_output()

    backend_to = mmBertCpuInferenceBackend(
        model_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        inference_timeout_ms=100,
        predict_fn=very_slow_predict,
    )
    backend_to.load_and_warmup()
    with pytest.raises(InferenceTimeoutError):
        await backend_to.predict("slow")
    backend_to.shutdown(wait=True)
