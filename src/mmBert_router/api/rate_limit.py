"""Bounded in-memory token-bucket rate limiter per client IP."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class _Bucket:
    tokens: float
    last_refill: float


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after_s: int
    retry_after_s: int


class BoundedRateLimiter:
    """Memory-bounded per-IP token-bucket limiter protecting shared CPU hosts."""

    def __init__(
        self,
        *,
        rate_per_minute: int = 20,
        burst: int = 5,
        max_clients: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate_per_minute = max(1, rate_per_minute)
        self._refill_per_sec = self._rate_per_minute / 60.0
        self._capacity = float(max(1, burst))
        self._max_clients = max(16, max_clients)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()

    @property
    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._buckets)

    def check(self, client_key: str) -> RateLimitResult:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(client_key)
            if bucket is None:
                bucket = _Bucket(tokens=self._capacity, last_refill=now)
                self._buckets[client_key] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_refill)
                bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._refill_per_sec)
                bucket.last_refill = now
                self._buckets.move_to_end(client_key)

            # Evict oldest clients if cardinality explodes (anti-RAM-DoS)
            while len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                tokens_to_full = self._capacity - bucket.tokens
                reset_s = max(1, math.ceil(tokens_to_full / self._refill_per_sec))
                return RateLimitResult(
                    allowed=True,
                    limit=self._rate_per_minute,
                    remaining=int(bucket.tokens),
                    reset_after_s=reset_s,
                    retry_after_s=0,
                )

            deficit = 1.0 - bucket.tokens
            retry_s = max(1, math.ceil(deficit / self._refill_per_sec))
            tokens_to_full = self._capacity - bucket.tokens
            reset_s = max(retry_s, math.ceil(tokens_to_full / self._refill_per_sec))
            return RateLimitResult(
                allowed=False,
                limit=self._rate_per_minute,
                remaining=0,
                reset_after_s=reset_s,
                retry_after_s=retry_s,
            )
