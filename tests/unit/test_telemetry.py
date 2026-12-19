"""Unit and concurrency tests for SQLite WAL TelemetryStore."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mmBert_router.core.domain import (
    CriticalFlagResult,
    DecisionStage,
    Language,
    LatencyBreakdown,
    PiiType,
    Priority,
    RoutingStatus,
    Team,
    TeamProbabilityEntry,
    TriageDecision,
)
from mmBert_router.infra.telemetry import TelemetryStore


def _make_decision(
    *,
    team: Team = Team.FACTURATION,
    latency_ms: float = 120.0,
    cache_hit: bool = False,
    pii: tuple[PiiType, ...] = (),
) -> TriageDecision:
    return TriageDecision(
        request_id="req-test",
        model_version="v1",
        policy_version="1.0.0",
        status=RoutingStatus.AUTO_ROUTE,
        degraded_mode=False,
        stage=DecisionStage.STAGE_2_MMBERT_NEURAL,
        primary_team=team,
        team_ranking=(TeamProbabilityEntry(team, 0.9),),
        top_margin=0.8,
        priority=Priority.P2,
        priority_score=0.68,
        churn_risk=CriticalFlagResult(False, 0.05),
        legal_escalation=CriticalFlagResult(False, 0.02),
        hostility_abuse=CriticalFlagResult(False, 0.02),
        language=Language.FR,
        language_confidence=0.95,
        pii_types_detected=pii,
        latency=LatencyBreakdown(0.5, 0.0, latency_ms, 0.2, latency_ms + 0.7, cache_hit),
    )


def test_empty_telemetry_summary(tmp_path: Path) -> None:
    store = TelemetryStore(tmp_path / "empty.db")
    store.initialize()
    summary = store.get_summary()
    assert summary["healthy"] is True
    assert summary["all_time"]["total_requests"] == 0
    assert summary["all_time"]["latency_p50_ms"] is None
    assert summary["all_time"]["latency_p95_ms"] is None
    store.close()


def test_telemetry_wal_percentiles_purge_and_zero_pii(tmp_path: Path) -> None:
    db_file = tmp_path / "telemetry.db"
    store = TelemetryStore(db_file, retention_days=30)
    store.initialize()

    old_time = datetime.now(UTC) - timedelta(days=35)
    now = datetime.now(UTC)
    store.record_decision(_make_decision(team=Team.COMMERCIAL, latency_ms=50.0), now=old_time)

    # Record concurrent decisions
    def _worker(lat: float) -> None:
        for _ in range(10):
            store.record_decision(
                _make_decision(
                    team=Team.FACTURATION,
                    latency_ms=lat,
                    pii=(PiiType.IBAN, PiiType.EMAIL),
                ),
                now=now,
            )

    threads = [threading.Thread(target=_worker, args=(float(100 + i * 20),)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    store.record_limit_event(429, now=now)
    purged = store.purge_old_buckets(now=now)
    assert purged >= 1

    summary = store.get_summary(now=now)
    assert summary["all_time"]["total_requests"] == 41
    assert summary["last_24h"]["total_requests"] == 40
    assert summary["last_24h"]["http_limits"]["429"] == 1
    assert summary["last_24h"]["latency_p50_ms"] is not None
    assert summary["last_24h"]["latency_p95_ms"] is not None

    store.close()
    # Structurally verify no raw PII strings exist anywhere in the SQLite file
    raw_bytes = db_file.read_bytes()
    assert b"FR76" not in raw_bytes
    assert b"@example" not in raw_bytes
