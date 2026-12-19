"""Integration tests for FastAPI contracts, RFC 9457 errors, rate limits, idempotency, and PII hygiene."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mmBert_router.api.app import create_app
from mmBert_router.config import load_settings
from mmBert_router.core.backend import QueueFullError
from mmBert_router.core.stub_backend import StubInferenceBackend


def _build_client(
    tmp_path: Path,
    *,
    rate_limit_burst: int = 5,
    rate_limit_per_minute: int = 20,
    backend_override: StubInferenceBackend | None = None,
) -> TestClient:
    settings = load_settings(
        {
            "APP_ENV": "test",
            "INFERENCE_BACKEND": "stub",
            "SQLITE_DB_PATH": str(tmp_path / "telemetry.db"),
            "RATE_LIMIT_BURST": str(rate_limit_burst),
            "RATE_LIMIT_PER_MINUTE": str(rate_limit_per_minute),
            "CORS_ALLOWED_ORIGINS": "https://mmBert-ticket-router-r-d.lombardandco.fr",
            "FRONTEND_DIST_DIR": str(tmp_path / "no-dist"),
        }
    )
    app = create_app(settings, backend_override=backend_override)
    return TestClient(app)


def test_healthz_readyz_examples_benchmarks_openapi(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.headers["X-Content-Type-Options"] == "nosniff"
        assert "Content-Security-Policy" in h.headers

        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json()["ready"] is True

        ex = client.get("/v1/examples")
        assert ex.status_code == 200
        assert len(ex.json()["examples"]) == 8

        m = client.get("/v1/metrics/summary")
        assert m.status_code == 200
        assert m.json()["all_time"]["total_requests"] == 0

        oa = client.get("/openapi.json")
        assert oa.status_code == 200
        assert "/v1/triage" in oa.json()["paths"]


def test_triage_happy_path_and_headers(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/v1/triage",
            json={"text": "Bonjour, ma facture FAC-99 comporte un double prélèvement."},
            headers={"X-Request-Id": "trace-abc-123"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["request_id"] == "trace-abc-123"
        assert data["primary_team"] == "facturation"
        assert data["stage"] == "STAGE_2_STUB_DEV"
        assert data["inference_backend"] == "stub"
        assert resp.headers["X-Request-Id"] == "trace-abc-123"
        assert "X-Model-Version" in resp.headers
        assert "X-Policy-Version" in resp.headers
        assert "X-Inference-Latency-Ms" in resp.headers
        assert "X-RateLimit-Limit" in resp.headers


def test_validation_and_payload_size_errors_rfc9457(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        r_empty = client.post("/v1/triage", json={"text": "   "})
        assert r_empty.status_code == 422
        assert r_empty.headers["content-type"].startswith("application/problem+json")

        r_long = client.post("/v1/triage", json={"text": "a" * 4001})
        assert r_long.status_code == 422

        r_extra = client.post("/v1/triage", json={"text": "ok", "evil": 1})
        assert r_extra.status_code == 422

        r_big = client.post(
            "/v1/triage",
            content=b'{"text": "' + b"a" * 20_000 + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert r_big.status_code == 413


def test_rate_limit_429_and_retry_after(tmp_path: Path) -> None:
    with _build_client(tmp_path, rate_limit_burst=2, rate_limit_per_minute=2) as client:
        assert client.post("/v1/triage", json={"text": "Ticket 1 facture"}).status_code == 200
        assert client.post("/v1/triage", json={"text": "Ticket 2 facture"}).status_code == 200
        r429 = client.post("/v1/triage", json={"text": "Ticket 3 facture"})
        assert r429.status_code == 429
        assert int(r429.headers["Retry-After"]) >= 1
        assert "4-core CPU" in r429.json()["detail"]


def test_idempotency_replay_and_conflict(tmp_path: Path) -> None:
    backend = StubInferenceBackend()
    with _build_client(tmp_path, backend_override=backend) as client:
        h = {"Idempotency-Key": "idem-key-001"}
        r1 = client.post("/v1/triage", json={"text": "Problème de facture mensuelle."}, headers=h)
        assert r1.status_code == 200
        assert backend.call_count == 1

        r2 = client.post("/v1/triage", json={"text": "Problème de facture mensuelle."}, headers=h)
        assert r2.status_code == 200
        assert r2.headers.get("X-Idempotent-Replay") == "true"
        assert r2.json()["request_id"] == r1.json()["request_id"]
        assert backend.call_count == 1

        r3 = client.post(
            "/v1/triage", json={"text": "Autre texte complètement différent."}, headers=h
        )
        assert r3.status_code == 409


def test_load_shedding_503_and_optional_degraded_fallback(tmp_path: Path) -> None:
    backend = StubInferenceBackend(fail_with=QueueFullError("busy"))
    with _build_client(tmp_path, backend_override=backend) as client:
        r503 = client.post("/v1/triage", json={"text": "Ticket standard facture."})
        assert r503.status_code == 503
        assert int(r503.headers["Retry-After"]) >= 1

        r_fb = client.post(
            "/v1/triage",
            json={
                "text": "Ticket standard facture.",
                "execution_mode": "deterministic_fallback_allowed",
            },
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["degraded_mode"] is True
        assert r_fb.json()["stage"] == "STAGE_1_FALLBACK"


def test_request_id_sanitization_and_xff_spoof_resistance(tmp_path: Path) -> None:
    from mmBert_router.api.app import _extract_client_ip, _parse_trusted_networks
    from mmBert_router.api.middleware import sanitize_request_id

    assert sanitize_request_id("bad id with spaces;drop") != "bad id with spaces;drop"
    assert sanitize_request_id("good-req_id.123") == "good-req_id.123"

    trusted = _parse_trusted_networks(("127.0.0.1", "172.16.0.0/12"))

    class _FakeClient:
        host = "172.18.0.2"

    class _FakeReq:
        client = _FakeClient()

        def __init__(self) -> None:
            self.headers = {"x-forwarded-for": "9.9.9.9, 203.0.113.42"}

    # Rightmost untrusted IP is Traefik's appended real client IP (203.0.113.42), NOT spoofed 9.9.9.9
    assert _extract_client_ip(_FakeReq(), trusted) == "203.0.113.42"  # type: ignore[arg-type]

    # Test with non-trusted peer: ignore X-Forwarded-For completely
    class _UntrustedClient:
        host = "198.51.100.7"

    class _UntrustedReq:
        client = _UntrustedClient()

        def __init__(self) -> None:
            self.headers = {"x-forwarded-for": "1.2.3.4"}

    assert _extract_client_ip(_UntrustedReq(), trusted) == "198.51.100.7"  # type: ignore[arg-type]


async def test_chunked_body_limit_blocks_without_content_length(tmp_path: Path) -> None:
    from mmBert_router.api.middleware import SecurityAndLoggingMiddleware

    sent: list[dict[str, object]] = []

    async def dummy_app(scope: object, receive: object, send: object) -> None:
        pass

    chunks = [b"x" * 10_000, b"y" * 10_000]
    idx = 0

    async def receive() -> dict[str, object]:
        nonlocal idx
        chunk = chunks[idx]
        idx += 1
        return {"type": "http.request", "body": chunk, "more_body": idx < len(chunks)}

    async def send(msg: dict[str, object]) -> None:
        sent.append(msg)

    mw = SecurityAndLoggingMiddleware(dummy_app, max_body_bytes=16_384)
    await mw(
        {"type": "http", "method": "POST", "path": "/v1/triage", "headers": []},
        receive,
        send,
    )
    assert sent[0]["status"] == 413
