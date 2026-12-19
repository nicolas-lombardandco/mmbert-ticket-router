"""Shared atomic concurrency admission control and 3-state circuit breaker."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from mmBert_router.core.backend import (
    CircuitOpenError,
    InferenceError,
    InferenceTimeoutError,
    QueueFullError,
)

T = TypeVar("T")


class CircuitBreaker:
    """Three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "OPEN" and (self._clock() - self._opened_at) >= self._cooldown_s:
                return "HALF_OPEN"
            return self._state

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == "CLOSED":
                return True
            if self._state == "OPEN":
                if (self._clock() - self._opened_at) >= self._cooldown_s:
                    self._state = "HALF_OPEN"
                    return True
                return False
            return True  # HALF_OPEN probe

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._state = "CLOSED"

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._state == "HALF_OPEN" or self._consecutive_failures >= self._failure_threshold:
                self._state = "OPEN"
                self._opened_at = self._clock()


class BoundedAsyncExecutor:
    """Atomic bounded admission controller preventing queue races and semaphore leaks."""

    def __init__(
        self,
        *,
        max_concurrent: int = 1,
        max_queue_depth: int = 4,
        queue_wait_timeout_ms: int = 1500,
        inference_timeout_ms: int = 3000,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_cooldown_s: float = 30.0,
        thread_name_prefix: str = "cpu-worker",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_concurrent = max_concurrent
        self._max_queue_depth = max_queue_depth
        self._max_in_flight = max_concurrent + max_queue_depth
        self._queue_wait_timeout_s = queue_wait_timeout_ms / 1000.0
        self._inference_timeout_s = inference_timeout_ms / 1000.0
        self._clock = clock

        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent, thread_name_prefix=thread_name_prefix
        )
        self._circuit = CircuitBreaker(
            failure_threshold=circuit_breaker_threshold,
            cooldown_s=circuit_breaker_cooldown_s,
            clock=clock,
        )
        self._admission_lock = asyncio.Lock()
        self._in_flight = 0
        self._running_count = 0

    @property
    def queue_depth(self) -> int:
        return max(0, self._in_flight - self._running_count)

    @property
    def max_queue_depth(self) -> int:
        return self._max_queue_depth

    @property
    def circuit_state(self) -> str:
        return self._circuit.state

    async def run(self, fn: Callable[..., T], *args: Any) -> tuple[T, float, float]:
        """Run a sync callable with atomic admission, timeout protection, and circuit breaker."""
        if not self._circuit.allow_request():
            raise CircuitOpenError("Circuit breaker is OPEN; inference temporarily paused.")

        async with self._admission_lock:
            if self._in_flight >= self._max_in_flight:
                raise QueueFullError(
                    f"CPU inference queue full ({self._max_queue_depth} waiting, "
                    f"{self._max_concurrent} active)."
                )
            self._in_flight += 1

        t_wait_start = self._clock()
        acquired = False
        released_by_callback = False
        try:
            try:
                await asyncio.wait_for(
                    self._semaphore.acquire(), timeout=self._queue_wait_timeout_s
                )
                acquired = True
            except TimeoutError as exc:
                raise InferenceTimeoutError("Timed out waiting for CPU inference slot.") from exc

            queue_wait_ms = max(0.0, (self._clock() - t_wait_start) * 1000.0)
            async with self._admission_lock:
                self._running_count += 1

            t_inf_start = self._clock()
            loop = asyncio.get_running_loop()
            future = loop.run_in_executor(self._executor, fn, *args)
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(future), timeout=self._inference_timeout_s
                )
            except TimeoutError as exc:
                released_by_callback = True
                self._circuit.record_failure()

                def _cleanup_after_thread(_fut: asyncio.Future[Any]) -> None:
                    self._running_count = max(0, self._running_count - 1)
                    self._in_flight = max(0, self._in_flight - 1)
                    self._semaphore.release()

                future.add_done_callback(
                    lambda fut: loop.call_soon_threadsafe(_cleanup_after_thread, fut)
                )
                raise InferenceTimeoutError(
                    f"Inference exceeded {self._inference_timeout_s * 1000:.0f} ms timeout."
                ) from exc

            inference_ms = max(0.0, (self._clock() - t_inf_start) * 1000.0)
            self._circuit.record_success()
            return result, round(queue_wait_ms, 3), round(inference_ms, 3)
        except InferenceError:
            if not released_by_callback:
                self._circuit.record_failure()
            raise
        except Exception as exc:
            self._circuit.record_failure()
            raise InferenceError(f"Unexpected inference failure: {exc}") from exc
        finally:
            if not released_by_callback:
                if acquired:
                    async with self._admission_lock:
                        self._running_count = max(0, self._running_count - 1)
                    self._semaphore.release()
                async with self._admission_lock:
                    self._in_flight = max(0, self._in_flight - 1)

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
