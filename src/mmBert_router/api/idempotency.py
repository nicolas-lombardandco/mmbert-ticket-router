"""Bounded in-memory idempotency store with payload digest conflict detection."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class IdempotencyConflictError(ValueError):
    """Raised when an Idempotency-Key is reused with a different request payload."""


@dataclass(frozen=True, slots=True)
class _IdempotencyRecord:
    payload_sha256: str
    response_body: dict[str, Any]
    expires_at: float


def hash_request_payload(text: str, execution_mode: str, include_scores: bool) -> str:
    digest = hashlib.sha256()
    digest.update(execution_mode.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(b"1" if include_scores else b"0")
    digest.update(b"\x00")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


class BoundedIdempotencyStore:
    """Thread-safe bounded cache (default 500 keys, 5-minute TTL)."""

    def __init__(
        self,
        *,
        max_keys: int = 500,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_keys = max(0, max_keys)
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, _IdempotencyRecord] = OrderedDict()

    def lookup(self, key: str, payload_sha256: str) -> dict[str, Any] | None:
        if self._max_keys == 0:
            return None
        now = self._clock()
        with self._lock:
            record = self._store.get(key)
            if record is None:
                return None
            if now >= record.expires_at:
                del self._store[key]
                return None
            if record.payload_sha256 != payload_sha256:
                raise IdempotencyConflictError(
                    "Idempotency-Key was already used with a different request payload."
                )
            self._store.move_to_end(key)
            return dict(record.response_body)

    def store(self, key: str, payload_sha256: str, response_body: dict[str, Any]) -> None:
        if self._max_keys == 0:
            return
        expires_at = self._clock() + self._ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _IdempotencyRecord(
                payload_sha256=payload_sha256,
                response_body=dict(response_body),
                expires_at=expires_at,
            )
            while len(self._store) > self._max_keys:
                self._store.popitem(last=False)
