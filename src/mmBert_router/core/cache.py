"""Bounded LRU+TTL cache keyed strictly by SHA-256 digest (never stores raw ticket text)."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from mmBert_router.core.domain import TriageDecision


def compute_cache_key(
    normalized_text: str,
    *,
    policy_version: str,
    model_version: str,
) -> str:
    """Compute a deterministic SHA-256 cache key without storing raw text."""
    digest = hashlib.sha256()
    digest.update(policy_version.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(model_version.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(normalized_text.encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    decision: TriageDecision
    expires_at: float


class BoundedDecisionCache:
    """Thread-safe bounded LRU+TTL cache for TriageDecision objects."""

    def __init__(
        self,
        *,
        max_entries: int = 64,
        ttl_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0.")
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0.")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def get(self, key: str) -> TriageDecision | None:
        if self._max_entries == 0 or self._ttl_seconds == 0:
            return None
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return entry.decision

    def set(self, key: str, decision: TriageDecision) -> None:
        if self._max_entries == 0 or self._ttl_seconds == 0:
            return
        expires_at = self._clock() + self._ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(decision=decision, expires_at=expires_at)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
