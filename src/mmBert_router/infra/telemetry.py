"""SQLite WAL aggregated telemetry store — structurally incapable of storing PII."""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mmBert_router.core.domain import TriageDecision

logger = logging.getLogger(__name__)

# Fixed latency histogram bucket upper bounds (in ms)
LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    25.0,
    50.0,
    100.0,
    150.0,
    200.0,
    250.0,
    350.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
    math.inf,
)


TOKEN_BUCKET_ORDER: tuple[str, ...] = ("<=128", "129-350", "351-700", "701-1024")


def token_bucket_label(effective_tokens: int) -> str:
    if effective_tokens <= 128:
        return "<=128"
    if effective_tokens <= 350:
        return "129-350"
    if effective_tokens <= 700:
        return "351-700"
    return "701-1024"


def _bucket_index(latency_ms: float) -> int:
    for idx, upper in enumerate(LATENCY_BUCKETS_MS):
        if latency_ms <= upper:
            return idx
    return len(LATENCY_BUCKETS_MS) - 1


def _percentile_from_histogram(counts: list[int], q: float) -> float | None:
    total = sum(counts)
    if total == 0:
        return None
    target = total * q
    cumulative = 0
    prev_upper = 0.0
    for idx, count in enumerate(counts):
        cumulative += count
        upper = LATENCY_BUCKETS_MS[idx]
        if cumulative >= target:
            if math.isinf(upper):
                return round(prev_upper, 2)
            in_bucket_frac = (target - (cumulative - count)) / max(count, 1)
            return round(prev_upper + (upper - prev_upper) * in_bucket_frac, 2)
        prev_upper = upper
    return None


def _current_hour_utc(now: datetime | None = None) -> str:
    dt = now or datetime.now(UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00Z")


class TelemetryStore:
    """Thread-safe SQLite WAL store for anonymous aggregated counters only."""

    def __init__(self, db_path: Path, *, retention_days: int = 30) -> None:
        self._db_path = db_path
        self._retention_days = retention_days
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._last_write_ok = True
        self._last_error: str | None = None

    @property
    def db_path(self) -> Path:
        return self._db_path

    def initialize(self) -> None:
        """Create schema and enable WAL mode."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hourly_counters (
                hour_utc TEXT NOT NULL,
                dimension TEXT NOT NULL,
                value TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (hour_utc, dimension, value)
            );

            CREATE TABLE IF NOT EXISTS total_counters (
                dimension TEXT NOT NULL,
                value TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (dimension, value)
            );

            CREATE TABLE IF NOT EXISTS hourly_latency_buckets (
                hour_utc TEXT NOT NULL,
                bucket_idx INTEGER NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (hour_utc, bucket_idx)
            );

            CREATE TABLE IF NOT EXISTS total_latency_buckets (
                bucket_idx INTEGER NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (bucket_idx)
            );

            CREATE TABLE IF NOT EXISTS token_bucket_latency (
                token_bucket TEXT NOT NULL,
                bucket_idx INTEGER NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (token_bucket, bucket_idx)
            );
            """
        )
        conn.commit()
        with self._lock:
            self._conn = conn
            self._last_write_ok = True
            self._last_error = None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def is_healthy(self) -> bool:
        with self._lock:
            if self._conn is None:
                return False
            try:
                self._conn.execute("SELECT 1").fetchone()
                return self._last_write_ok
            except sqlite3.Error:
                return False

    def _increment(
        self,
        conn: sqlite3.Connection,
        hour_utc: str,
        pairs: list[tuple[str, str]],
        latency_ms: float | None = None,
    ) -> None:
        conn.executemany(
            """
            INSERT INTO hourly_counters (hour_utc, dimension, value, count)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(hour_utc, dimension, value) DO UPDATE SET count = count + 1
            """,
            [(hour_utc, dim, val) for dim, val in pairs],
        )
        conn.executemany(
            """
            INSERT INTO total_counters (dimension, value, count)
            VALUES (?, ?, 1)
            ON CONFLICT(dimension, value) DO UPDATE SET count = count + 1
            """,
            pairs,
        )
        if latency_ms is not None:
            b_idx = _bucket_index(latency_ms)
            conn.execute(
                """
                INSERT INTO hourly_latency_buckets (hour_utc, bucket_idx, count)
                VALUES (?, ?, 1)
                ON CONFLICT(hour_utc, bucket_idx) DO UPDATE SET count = count + 1
                """,
                (hour_utc, b_idx),
            )
            conn.execute(
                """
                INSERT INTO total_latency_buckets (bucket_idx, count)
                VALUES (?, 1)
                ON CONFLICT(bucket_idx) DO UPDATE SET count = count + 1
                """,
                (b_idx,),
            )

    def record_decision(self, decision: TriageDecision, *, now: datetime | None = None) -> None:
        """Record anonymous aggregated counters for a triage decision (never fails caller)."""
        pairs: list[tuple[str, str]] = [
            ("requests", "total"),
            ("team", decision.primary_team.value),
            ("priority", decision.priority.value),
            ("status", decision.status.value),
            ("stage", decision.stage.value),
            ("language", decision.language.value),
        ]
        if decision.latency.cache_hit:
            pairs.append(("cache", "hit"))
        else:
            pairs.append(("cache", "miss"))
        if decision.degraded_mode:
            pairs.append(("degraded", "true"))
        if decision.churn_risk.active:
            pairs.append(("flag", "churn_risk"))
        if decision.legal_escalation.active:
            pairs.append(("flag", "legal_escalation"))
        if decision.hostility_abuse.active:
            pairs.append(("flag", "hostility_abuse"))
        for pii in decision.pii_types_detected:
            pairs.append(("pii_type", pii.value))
        if decision.hygiene_applied:
            pairs.append(("hygiene", "applied"))
        tb_label = token_bucket_label(decision.effective_tokens or decision.input_tokens)
        pairs.append(("token_bucket", tb_label))

        # Only track non-cache latencies in the main latency histogram for honest CPU percentiles
        latency_for_hist = None if decision.latency.cache_hit else decision.latency.total_ms
        self._safe_write(pairs, latency_for_hist, now=now, token_bucket=tb_label)

    def record_limit_event(self, status_code: int, *, now: datetime | None = None) -> None:
        """Record HTTP 429 or 503 load-shedding events."""
        self._safe_write([("http_limit", str(status_code))], None, now=now)

    def _safe_write(
        self,
        pairs: list[tuple[str, str]],
        latency_ms: float | None,
        *,
        now: datetime | None = None,
        token_bucket: str | None = None,
    ) -> None:
        hour_utc = _current_hour_utc(now)
        with self._lock:
            if self._conn is None:
                return
            try:
                self._increment(self._conn, hour_utc, pairs, latency_ms)
                if latency_ms is not None and token_bucket is not None:
                    b_idx = _bucket_index(latency_ms)
                    self._conn.execute(
                        """
                        INSERT INTO token_bucket_latency (token_bucket, bucket_idx, count)
                        VALUES (?, ?, 1)
                        ON CONFLICT(token_bucket, bucket_idx) DO UPDATE SET count = count + 1
                        """,
                        (token_bucket, b_idx),
                    )
                self._conn.commit()
                self._last_write_ok = True
                self._last_error = None
            except sqlite3.Error as exc:
                self._last_write_ok = False
                self._last_error = str(exc)
                logger.warning("telemetry_write_failed", extra={"error": str(exc)})

    def purge_old_buckets(self, *, now: datetime | None = None) -> int:
        """Delete hourly rows older than retention_days while preserving total_counters."""
        cutoff = ((now or datetime.now(UTC)) - timedelta(days=self._retention_days)).strftime(
            "%Y-%m-%dT%H:00:00Z"
        )
        with self._lock:
            if self._conn is None:
                return 0
            try:
                cur1 = self._conn.execute(
                    "DELETE FROM hourly_counters WHERE hour_utc < ?", (cutoff,)
                )
                cur2 = self._conn.execute(
                    "DELETE FROM hourly_latency_buckets WHERE hour_utc < ?", (cutoff,)
                )
                self._conn.commit()
                return (cur1.rowcount or 0) + (cur2.rowcount or 0)
            except sqlite3.Error as exc:
                logger.warning("telemetry_purge_failed", extra={"error": str(exc)})
                return 0

    def _read_scope(
        self,
        conn: sqlite3.Connection,
        *,
        since_hour: str | None = None,
    ) -> dict[str, Any]:
        dims: dict[str, dict[str, int]] = {}
        if since_hour is None:
            rows = conn.execute("SELECT dimension, value, count FROM total_counters").fetchall()
            bucket_rows = conn.execute(
                "SELECT bucket_idx, count FROM total_latency_buckets"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT dimension, value, SUM(count)
                FROM hourly_counters
                WHERE hour_utc >= ?
                GROUP BY dimension, value
                """,
                (since_hour,),
            ).fetchall()
            bucket_rows = conn.execute(
                """
                SELECT bucket_idx, SUM(count)
                FROM hourly_latency_buckets
                WHERE hour_utc >= ?
                GROUP BY bucket_idx
                """,
                (since_hour,),
            ).fetchall()

        for dim, val, cnt in rows:
            dims.setdefault(str(dim), {})[str(val)] = int(cnt)

        hist = [0] * len(LATENCY_BUCKETS_MS)
        for b_idx, cnt in bucket_rows:
            idx = int(b_idx)
            if 0 <= idx < len(hist):
                hist[idx] = int(cnt)

        total_reqs = dims.get("requests", {}).get("total", 0)
        cache_hits = dims.get("cache", {}).get("hit", 0)
        hygiene_hits = dims.get("hygiene", {}).get("applied", 0)

        return {
            "total_requests": total_reqs,
            "by_team": dims.get("team", {}),
            "by_priority": dims.get("priority", {}),
            "by_status": dims.get("status", {}),
            "by_stage": dims.get("stage", {}),
            "by_language": dims.get("language", {}),
            "critical_flags": dims.get("flag", {}),
            "cache": dims.get("cache", {}),
            "cache_hit_rate": round(cache_hits / total_reqs, 4) if total_reqs > 0 else 0.0,
            "hygiene_applied_rate": round(hygiene_hits / total_reqs, 4) if total_reqs > 0 else 0.0,
            "http_limits": dims.get("http_limit", {}),
            "degraded_requests": dims.get("degraded", {}).get("true", 0),
            "latency_p50_ms": _percentile_from_histogram(hist, 0.50),
            "latency_p95_ms": _percentile_from_histogram(hist, 0.95),
            "latency_samples": sum(hist),
        }

    def _read_latency_by_token_bucket(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        tb_hists: dict[str, list[int]] = {
            lbl: [0] * len(LATENCY_BUCKETS_MS) for lbl in TOKEN_BUCKET_ORDER
        }
        rows = conn.execute(
            "SELECT token_bucket, bucket_idx, count FROM token_bucket_latency"
        ).fetchall()
        for tb, b_idx, cnt in rows:
            lbl = str(tb)
            idx = int(b_idx)
            if lbl in tb_hists and 0 <= idx < len(LATENCY_BUCKETS_MS):
                tb_hists[lbl][idx] = int(cnt)
        return [
            {
                "bucket": lbl,
                "count": sum(tb_hists[lbl]),
                "p50_ms": _percentile_from_histogram(tb_hists[lbl], 0.50),
                "p95_ms": _percentile_from_histogram(tb_hists[lbl], 0.95),
            }
            for lbl in TOKEN_BUCKET_ORDER
        ]

    def get_summary(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Return cumulative and last-24h anonymous telemetry summaries."""
        since_24h = ((now or datetime.now(UTC)) - timedelta(hours=24)).strftime(
            "%Y-%m-%dT%H:00:00Z"
        )
        with self._lock:
            if self._conn is None:
                return {
                    "all_time": self._empty_scope(),
                    "last_24h": self._empty_scope(),
                    "latency_by_token_bucket": [],
                    "healthy": False,
                }
            try:
                all_time = self._read_scope(self._conn, since_hour=None)
                last_24h = self._read_scope(self._conn, since_hour=since_24h)
                by_tok = self._read_latency_by_token_bucket(self._conn)
                return {
                    "healthy": self._last_write_ok,
                    "retention_days": self._retention_days,
                    "all_time": all_time,
                    "last_24h": last_24h,
                    "latency_by_token_bucket": by_tok,
                    "generated_at_epoch": round(time.time(), 2),
                }
            except sqlite3.Error as exc:
                logger.warning("telemetry_read_failed", extra={"error": str(exc)})
                return {
                    "all_time": self._empty_scope(),
                    "last_24h": self._empty_scope(),
                    "healthy": False,
                }

    @staticmethod
    def _empty_scope() -> dict[str, Any]:
        return {
            "total_requests": 0,
            "by_team": {},
            "by_priority": {},
            "by_status": {},
            "by_stage": {},
            "by_language": {},
            "critical_flags": {},
            "cache": {},
            "http_limits": {},
            "degraded_requests": 0,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "latency_samples": 0,
        }
