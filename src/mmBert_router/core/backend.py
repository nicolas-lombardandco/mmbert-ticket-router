"""Abstract inference backend contract and typed runtime exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mmBert_router.core.domain import ModelPrediction


class InferenceError(RuntimeError):
    """Base exception for inference backend failures."""


class ModelNotReadyError(InferenceError):
    """Raised when the inference backend has not finished loading/warming up."""


class QueueFullError(InferenceError):
    """Raised when the bounded inference queue is full (load shedding -> HTTP 503)."""


class InferenceTimeoutError(InferenceError):
    """Raised when queue wait or model inference exceeds its strict time budget."""


class CircuitOpenError(InferenceError):
    """Raised when the circuit breaker is open after repeated backend failures."""


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Raw output from an InferenceBackend with precise timing metadata."""

    prediction: ModelPrediction
    queue_wait_ms: float
    inference_ms: float


@dataclass(frozen=True, slots=True)
class BackendStatus:
    """Instantaneous health and concurrency state exposed to /readyz and metrics."""

    ready: bool
    model_version: str
    backend_name: str
    public_fallback_active: bool
    queue_depth: int
    max_queue_depth: int
    circuit_state: str
    max_context_tokens: int = 256


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol decoupling HybridTicketRouter from PyTorch/mmBert."""

    @property
    def model_version(self) -> str: ...

    def status(self) -> BackendStatus: ...

    def count_tokens(self, text: str) -> int: ...

    async def predict(self, text: str) -> InferenceResult: ...
