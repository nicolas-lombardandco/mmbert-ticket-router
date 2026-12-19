"""FastAPI application factory, lifecycle management, routes, and static SPA serving."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from mmBert_router import __version__
from mmBert_router.api.idempotency import (
    BoundedIdempotencyStore,
    IdempotencyConflictError,
    hash_request_payload,
)
from mmBert_router.api.middleware import SecurityAndLoggingMiddleware, apply_security_headers
from mmBert_router.api.rate_limit import BoundedRateLimiter
from mmBert_router.api.schemas import (
    CapabilitiesResponse,
    ProblemDetails,
    TokenCountRequest,
    TokenCountResponse,
    TriageRequest,
    TriageResponse,
)
from mmBert_router.config import AppSettings, ConfigurationError, load_settings
from mmBert_router.core.backend import (
    CircuitOpenError,
    InferenceBackend,
    InferenceError,
    InferenceTimeoutError,
    ModelNotReadyError,
    QueueFullError,
)
from mmBert_router.core.cache import BoundedDecisionCache
from mmBert_router.core.domain import ALL_LANGUAGES, ALL_TEAMS
from mmBert_router.core.guardrails import load_guardrail_rules
from mmBert_router.core.hygiene import apply_hygiene, load_hygiene_rules
from mmBert_router.core.normalizer import normalize_text
from mmBert_router.core.policy import load_routing_policy
from mmBert_router.core.router import HybridTicketRouter, TokenLimitExceededError
from mmBert_router.core.stub_backend import StubInferenceBackend
from mmBert_router.infra.finops import load_finops_catalog
from mmBert_router.infra.system_health import read_runtime_health
from mmBert_router.infra.telemetry import TelemetryStore

logger = logging.getLogger("mmBert_router.app")


def _configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(message)s",
    )


def _parse_trusted_networks(
    trusted_proxies: tuple[str, ...],
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for entry in trusted_proxies:
        with contextlib.suppress(ValueError):
            nets.append(ipaddress.ip_network(entry, strict=False))
    return tuple(nets)


def _is_trusted_ip(
    raw_ip: str,
    trusted_nets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    return any(addr in net for net in trusted_nets)


def _extract_client_ip(
    request: Request,
    trusted_nets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> str:
    """Safely extract the real client IP, resisting X-Forwarded-For spoofing.

    Only trusts forwarding headers when the immediate peer IP belongs to trusted_nets.
    Walks X-Forwarded-For from right to left and returns the first untrusted address.
    """
    peer_ip = request.client.host if (request.client and request.client.host) else "unknown"
    if not _is_trusted_ip(peer_ip, trusted_nets):
        return peer_ip[:64]

    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        for hop in reversed(hops):
            if not _is_trusted_ip(hop, trusted_nets):
                return hop[:64]
        if hops:
            return hops[0][:64]

    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip[:64]
    return peer_ip[:64]


def _problem_response(
    *,
    status: int,
    slug: str,
    title: str,
    detail: str,
    request_id: str | None = None,
    headers: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    body = ProblemDetails(
        type=f"https://mmBert-ticket-router.local/errors/{slug}",
        title=title,
        status=status,
        detail=detail,
        request_id=request_id,
        extra=extra,
    ).model_dump(exclude_none=True)
    resp = JSONResponse(
        status_code=status,
        content=body,
        media_type="application/problem+json",
        headers=headers or {},
    )
    apply_security_headers(resp)
    return resp


def _load_json_file(path: Path, fallback: Any) -> Any:
    if not path.is_file():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("static_artifact_load_failed", extra={"path": str(path), "error": str(exc)})
        return fallback


def create_app(
    settings: AppSettings | None = None,
    *,
    backend_override: InferenceBackend | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        policy = load_routing_policy(cfg.routing_policy_path)
        telemetry = TelemetryStore(cfg.sqlite_db_path, retention_days=cfg.metrics_retention_days)
        telemetry.initialize()
        telemetry.purge_old_buckets()

        async def _periodic_purge() -> None:
            while True:
                await asyncio.sleep(6 * 3600)
                telemetry.purge_old_buckets()

        purge_task = asyncio.create_task(_periodic_purge(), name="telemetry-purge")

        backend_ref: Any = None
        if backend_override is not None:
            backend: InferenceBackend = backend_override
        elif cfg.inference_backend == "stub":
            backend = StubInferenceBackend()
        elif cfg.inference_backend == "onnx_cpu":
            from mmBert_router.infra.onnx_backend import OnnxCpuInferenceBackend

            onnx_be = OnnxCpuInferenceBackend(
                model_dir=cfg.model_dir,
                manifest_path=cfg.model_manifest_path,
                precision=cfg.onnx_precision,
                cpu_threads=cfg.cpu_threads,
                interop_threads=cfg.interop_threads,
                max_concurrent=cfg.max_concurrent_inferences,
                max_queue_depth=cfg.max_queue_depth,
                queue_wait_timeout_ms=cfg.queue_wait_timeout_ms,
                inference_timeout_ms=cfg.inference_timeout_ms,
                strict_model_check=cfg.strict_model_check,
                circuit_breaker_threshold=cfg.circuit_breaker_threshold,
                circuit_breaker_cooldown_s=cfg.circuit_breaker_cooldown_s,
            )
            onnx_be.load_and_warmup()
            backend_ref = onnx_be
            backend = onnx_be
        else:
            from mmBert_router.infra.mmBert_backend import mmBertCpuInferenceBackend

            pt_be = mmBertCpuInferenceBackend(
                model_dir=cfg.model_dir,
                manifest_path=cfg.model_manifest_path,
                cpu_threads=cfg.cpu_threads,
                interop_threads=cfg.interop_threads,
                max_concurrent=cfg.max_concurrent_inferences,
                max_queue_depth=cfg.max_queue_depth,
                queue_wait_timeout_ms=cfg.queue_wait_timeout_ms,
                inference_timeout_ms=cfg.inference_timeout_ms,
                strict_model_check=cfg.strict_model_check,
                allow_public_fallback=cfg.allow_public_fallback,
                circuit_breaker_threshold=cfg.circuit_breaker_threshold,
                circuit_breaker_cooldown_s=cfg.circuit_breaker_cooldown_s,
            )
            pt_be.load_and_warmup()
            backend_ref = pt_be
            backend = pt_be

        # Derive effective max_input_tokens dynamically from loaded model capacity
        model_max_ctx = backend.status().max_context_tokens
        if cfg.max_input_tokens is not None and cfg.max_input_tokens > model_max_ctx:
            raise ConfigurationError(
                f"MAX_INPUT_TOKENS ({cfg.max_input_tokens}) exceeds loaded model capacity "
                f"({model_max_ctx})."
            )
        effective_max_tokens = (
            cfg.max_input_tokens if cfg.max_input_tokens is not None else model_max_ctx
        )

        hygiene_rules = (
            load_hygiene_rules(cfg.hygiene_rules_path)
            if cfg.hygiene_enabled and cfg.hygiene_rules_path.is_file()
            else None
        )
        guardrail_rules = (
            load_guardrail_rules(cfg.guardrail_rules_path)
            if cfg.guardrail_rules_path.is_file()
            else None
        )
        finops_catalog = (
            load_finops_catalog(cfg.finops_catalog_path)
            if cfg.finops_catalog_path.is_file()
            else None
        )

        cache = BoundedDecisionCache(
            max_entries=cfg.cache_max_entries,
            ttl_seconds=cfg.cache_ttl_seconds,
        )
        router = HybridTicketRouter(
            policy=policy,
            backend=backend,
            cache=cache,
            max_model_tokens=effective_max_tokens,
            over_limit_policy=cfg.over_limit_policy,
            truncation_head_ratio=cfg.truncation_head_ratio,
            hygiene_enabled=cfg.hygiene_enabled,
            hygiene_rules=hygiene_rules,
            guardrail_rules=guardrail_rules,
        )
        rate_limiter = BoundedRateLimiter(
            rate_per_minute=cfg.rate_limit_per_minute,
            burst=cfg.rate_limit_burst,
            max_clients=cfg.rate_limit_max_clients,
        )
        idempotency_store = BoundedIdempotencyStore(
            max_keys=cfg.idempotency_max_keys,
            ttl_seconds=cfg.idempotency_ttl_seconds,
        )

        app.state.settings = cfg
        app.state.started_monotonic = time.monotonic()
        app.state.effective_max_tokens = effective_max_tokens
        app.state.hygiene_rules = hygiene_rules
        app.state.finops_catalog = finops_catalog
        app.state.trusted_nets = _parse_trusted_networks(cfg.trusted_proxies)
        app.state.policy = policy
        app.state.backend = backend
        app.state.router = router
        app.state.telemetry = telemetry
        app.state.rate_limiter = rate_limiter
        app.state.idempotency_store = idempotency_store
        app.state.examples = _load_json_file(cfg.examples_path, [])
        app.state.benchmarks = _load_json_file(cfg.benchmarks_path, {})

        logger.info(
            json.dumps(
                {
                    "event": "app_started",
                    "version": __version__,
                    "backend": backend.status().backend_name,
                    "model_version": backend.model_version,
                    "policy_version": policy.policy_version,
                    "cpu_threads": cfg.cpu_threads,
                }
            )
        )
        try:
            yield
        finally:
            purge_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await purge_task
            if backend_ref is not None:
                backend_ref.shutdown(wait=True)
            telemetry.close()
            logger.info(json.dumps({"event": "app_stopped"}))

    app = FastAPI(
        title="mmBert-ticket-router API",
        version=__version__,
        description=(
            "Sovereign hybrid 3-stage customer ticket triage and routing engine powered by "
            "a fine-tuned multi-head mmBERT-base (322M) classifier on constrained CPU. "
            "Zero ticket persistence, GDPR by design."
        ),
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(SecurityAndLoggingMiddleware, max_body_bytes=cfg.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-Id", "Idempotency-Key"],
        expose_headers=[
            "X-Request-Id",
            "X-Model-Version",
            "X-Policy-Version",
            "X-Inference-Latency-Ms",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
            "Retry-After",
        ],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = str(first.get("msg", "Invalid request payload."))
        detail = f"{loc}: {msg}" if loc else msg
        return _problem_response(
            status=422,
            slug="validation-error",
            title="Unprocessable Entity",
            detail=detail,
            request_id=req_id,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, _exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("unhandled_api_error", extra={"request_id": req_id})
        return _problem_response(
            status=500,
            slug="internal-error",
            title="Internal Server Error",
            detail="An unexpected internal error occurred. No ticket content was stored.",
            request_id=req_id,
        )

    @app.get("/healthz", tags=["ops"])
    async def healthz(request: Request) -> dict[str, Any]:
        backend: InferenceBackend = request.app.state.backend
        status = backend.status()
        return {
            "status": "ok",
            "version": __version__,
            "backend": status.backend_name,
            "model_version": status.model_version,
            "public_fallback_active": status.public_fallback_active,
        }

    @app.get("/readyz", tags=["ops"])
    async def readyz(request: Request, response: Response) -> dict[str, Any]:
        backend: InferenceBackend = request.app.state.backend
        telemetry: TelemetryStore = request.app.state.telemetry
        b_status = backend.status()
        t_ok = telemetry.is_healthy()
        circuit_ok = b_status.circuit_state != "OPEN"
        ready = b_status.ready and t_ok and circuit_ok
        if not ready:
            response.status_code = 503
        return {
            "ready": ready,
            "backend_ready": b_status.ready,
            "backend_name": b_status.backend_name,
            "model_version": b_status.model_version,
            "public_fallback_active": b_status.public_fallback_active,
            "queue_depth": b_status.queue_depth,
            "max_queue_depth": b_status.max_queue_depth,
            "circuit_state": b_status.circuit_state,
            "telemetry_healthy": t_ok,
        }

    @app.get("/v1/capabilities", response_model=CapabilitiesResponse, tags=["meta"])
    async def get_capabilities(request: Request) -> CapabilitiesResponse:
        cfg_local: AppSettings = request.app.state.settings
        backend: InferenceBackend = request.app.state.backend
        b_status = backend.status()
        return CapabilitiesResponse(
            model_version=b_status.model_version,
            policy_version=request.app.state.policy.policy_version,
            inference_backend=b_status.backend_name,
            max_input_tokens=int(request.app.state.effective_max_tokens),
            over_limit_policy=cfg_local.over_limit_policy,
            truncation_head_ratio=cfg_local.truncation_head_ratio,
            max_payload_bytes=cfg_local.max_body_bytes,
            max_text_chars=cfg_local.max_text_chars,
            supported_languages=[lang.value for lang in ALL_LANGUAGES],
            supported_teams=[team.value for team in ALL_TEAMS],
            hygiene_enabled=(
                cfg_local.hygiene_enabled and request.app.state.hygiene_rules is not None
            ),
        )

    @app.post(
        "/v1/tokens/count",
        response_model=TokenCountResponse,
        responses={
            413: {"model": ProblemDetails},
            422: {"model": ProblemDetails},
            429: {"model": ProblemDetails},
        },
        tags=["meta"],
    )
    async def count_input_tokens(
        payload: TokenCountRequest,
        request: Request,
    ) -> Response | TokenCountResponse:
        req_id = getattr(request.state, "request_id", None)
        limiter: BoundedRateLimiter = request.app.state.rate_limiter
        client_ip = _extract_client_ip(request, request.app.state.trusted_nets)
        rl = limiter.check(client_ip)
        if not rl.allowed:
            return _problem_response(
                status=429,
                slug="rate-limit-exceeded",
                title="Too Many Requests",
                detail=f"Rate limit reached ({rl.limit}/min). Please retry in {rl.retry_after_s}s.",
                request_id=req_id,
                headers={"Retry-After": str(rl.retry_after_s)},
            )
        backend: InferenceBackend = request.app.state.backend
        cfg_local: AppSettings = request.app.state.settings
        cleaned = normalize_text(payload.text)
        hyg = apply_hygiene(
            cleaned,
            request.app.state.hygiene_rules,
            enabled=cfg_local.hygiene_enabled,
        )
        raw_tokens = backend.count_tokens(cleaned)
        effective_tokens = backend.count_tokens(hyg.cleaned_text)
        max_toks = int(request.app.state.effective_max_tokens)
        return TokenCountResponse(
            raw_tokens=raw_tokens,
            effective_tokens=effective_tokens,
            max_input_tokens=max_toks,
            exceeds_limit=effective_tokens > max_toks,
            hygiene_applied=list(hyg.hygiene_applied),
        )

    @app.get("/v1/examples", tags=["demo"])
    async def get_examples(request: Request) -> dict[str, Any]:
        return {"examples": request.app.state.examples}

    @app.get("/v1/benchmarks", tags=["benchmarks"])
    async def get_benchmarks(request: Request) -> dict[str, Any]:
        cfg_local: AppSettings = request.app.state.settings
        # Reload live from disk so new training/benchmark runs appear immediately without restart
        data: dict[str, Any] = dict(_load_json_file(cfg_local.benchmarks_path, {}))
        manifest = _load_json_file(cfg_local.model_manifest_path, None)
        head_cfg = _load_json_file(cfg_local.model_dir / "head_config.json", None)
        train_report = _load_json_file(cfg_local.model_dir / "training_report.json", None)

        if isinstance(manifest, dict):
            data["active_model"] = {
                "model_version": manifest.get("model_version"),
                "base_model": manifest.get("base_model"),
                "weights_sha256": manifest.get("weights_sha256"),
                "trained_at": manifest.get("trained_at"),
                "train_seconds": manifest.get("train_seconds"),
                "train_examples": manifest.get("train_examples"),
                "val_examples": manifest.get("val_examples"),
                "test_examples": manifest.get("test_examples"),
                "temperatures": manifest.get("temperatures", {}),
                "arch_version": (head_cfg or {}).get("arch_version", "v1_linear"),
                "pool_last_n_layers": (head_cfg or {}).get("pool_last_n_layers", 1),
                "head_hidden_dim": (head_cfg or {}).get("head_hidden_dim"),
                "max_length": (head_cfg or {}).get("max_length"),
            }
            bench_sha = data.get("weights_sha256")
            active_sha = manifest.get("weights_sha256")
            data["benchmark_matches_model"] = bool(
                bench_sha and active_sha and bench_sha == active_sha
            )
        if isinstance(train_report, dict):
            data["training_report"] = train_report
        runtime_bench = _load_json_file(
            cfg_local.benchmarks_path.parent / "runtime_benchmarks.json", None
        )
        if isinstance(runtime_bench, dict):
            data["runtime_benchmarks"] = runtime_bench
        return data

    @app.get("/v1/finops/catalog", response_model=None, tags=["benchmarks"])
    async def get_finops_catalog(request: Request) -> Response:
        catalog = request.app.state.finops_catalog
        if catalog is None:
            return _problem_response(
                status=404,
                slug="finops-catalog-unavailable",
                title="Not Found",
                detail="FinOps pricing catalog is not configured.",
                request_id=getattr(request.state, "request_id", None),
            )
        return JSONResponse(content=catalog.model_dump(mode="json"))

    @app.get("/v1/metrics/summary", tags=["telemetry"])
    async def get_metrics_summary(request: Request) -> dict[str, Any]:
        telemetry: TelemetryStore = request.app.state.telemetry
        backend: InferenceBackend = request.app.state.backend
        cfg_local: AppSettings = request.app.state.settings
        b_status = backend.status()
        summary = telemetry.get_summary()
        summary["runtime"] = {
            "backend_name": b_status.backend_name,
            "model_version": b_status.model_version,
            "policy_version": request.app.state.policy.policy_version,
            "queue_depth": b_status.queue_depth,
            "max_queue_depth": b_status.max_queue_depth,
            "circuit_state": b_status.circuit_state,
            "cpu_threads": cfg_local.cpu_threads,
            "rate_limit_per_minute": cfg_local.rate_limit_per_minute,
        }
        summary["runtime_health"] = read_runtime_health(
            cpu_threads=cfg_local.cpu_threads,
            max_concurrent_inferences=cfg_local.max_concurrent_inferences,
            max_queue_depth=b_status.max_queue_depth,
            circuit_breaker_state=b_status.circuit_state,
            uptime_seconds=time.monotonic() - float(request.app.state.started_monotonic),
        )
        return summary

    @app.post(
        "/v1/triage",
        response_model=TriageResponse,
        responses={
            409: {"model": ProblemDetails},
            413: {"model": ProblemDetails},
            422: {"model": ProblemDetails},
            429: {"model": ProblemDetails},
            503: {"model": ProblemDetails},
        },
        tags=["triage"],
    )
    async def triage_ticket(
        payload: TriageRequest,
        request: Request,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> Response | TriageResponse:
        req_id = getattr(request.state, "request_id", None)
        telemetry: TelemetryStore = request.app.state.telemetry
        limiter: BoundedRateLimiter = request.app.state.rate_limiter
        idem: BoundedIdempotencyStore = request.app.state.idempotency_store
        router: HybridTicketRouter = request.app.state.router
        cfg_local: AppSettings = request.app.state.settings

        # Enforce max text chars dynamically (in case configured < 4000)
        if len(payload.text) > cfg_local.max_text_chars:
            return _problem_response(
                status=422,
                slug="text-too-long",
                title="Unprocessable Entity",
                detail=(
                    f"Ticket text exceeds maximum allowed length of "
                    f"{cfg_local.max_text_chars} characters."
                ),
                request_id=req_id,
            )

        # Rate limiting per client IP (spoof-resistant behind trusted proxies)
        client_ip = _extract_client_ip(request, request.app.state.trusted_nets)
        rl = limiter.check(client_ip)
        rl_headers = {
            "X-RateLimit-Limit": str(rl.limit),
            "X-RateLimit-Remaining": str(rl.remaining),
            "X-RateLimit-Reset": str(rl.reset_after_s),
        }
        if not rl.allowed:
            telemetry.record_limit_event(429)
            rl_headers["Retry-After"] = str(rl.retry_after_s)
            return _problem_response(
                status=429,
                slug="rate-limit-exceeded",
                title="Too Many Requests",
                detail=(
                    f"Rate limit reached ({rl.limit} requests/min per IP) to protect this shared "
                    f"4-core CPU server. Please retry in {rl.retry_after_s}s."
                ),
                request_id=req_id,
                headers=rl_headers,
            )

        # Optional Idempotency-Key check
        idem_clean = idempotency_key.strip()[:128] if idempotency_key else None
        payload_hash = ""
        if idem_clean:
            payload_hash = hash_request_payload(
                payload.text, payload.execution_mode.value, payload.include_scores
            )
            try:
                replayed = idem.lookup(idem_clean, payload_hash)
            except IdempotencyConflictError as exc:
                return _problem_response(
                    status=409,
                    slug="idempotency-conflict",
                    title="Conflict",
                    detail=str(exc),
                    request_id=req_id,
                    headers=rl_headers,
                )
            if replayed is not None:
                resp_headers = {
                    **rl_headers,
                    "X-Model-Version": str(replayed.get("model_version", "")),
                    "X-Policy-Version": str(replayed.get("policy_version", "")),
                    "X-Inference-Latency-Ms": str(replayed.get("latency", {}).get("total_ms", 0.0)),
                    "X-Idempotent-Replay": "true",
                }
                return JSONResponse(status_code=200, content=replayed, headers=resp_headers)

        # Execute 3-stage hybrid triage pipeline
        try:
            decision = await router.triage(
                payload.text,
                request_id=req_id,
                execution_mode=payload.execution_mode,
                bypass_cache=payload.bypass_cache,
            )
        except TokenLimitExceededError as exc:
            return _problem_response(
                status=422,
                slug="token-limit-exceeded",
                title="Unprocessable Entity",
                detail=str(exc),
                request_id=req_id,
                headers=rl_headers,
                extra={
                    "raw_tokens": exc.raw_tokens,
                    "effective_tokens": exc.effective_tokens,
                    "max_input_tokens": exc.max_input_tokens,
                },
            )
        except (QueueFullError, CircuitOpenError, ModelNotReadyError, InferenceTimeoutError) as exc:
            telemetry.record_limit_event(503)
            rl_headers["Retry-After"] = "5"
            return _problem_response(
                status=503,
                slug="service-busy",
                title="Service Unavailable",
                detail=(
                    f"CPU inference capacity is temporarily saturated to protect neighboring "
                    f"services ({type(exc).__name__}). Please retry in 5s."
                ),
                request_id=req_id,
                headers=rl_headers,
            )
        except InferenceError:
            telemetry.record_limit_event(503)
            rl_headers["Retry-After"] = "5"
            return _problem_response(
                status=503,
                slug="inference-unavailable",
                title="Service Unavailable",
                detail="The inference engine encountered a temporary error. Please retry in 5s.",
                request_id=req_id,
                headers=rl_headers,
            )

        telemetry.record_decision(decision)
        request.state.routing_status = decision.status.value
        request.state.primary_team = decision.primary_team.value

        out_model = TriageResponse.from_domain(decision, include_scores=payload.include_scores)
        out_dict = out_model.model_dump(mode="json")

        if idem_clean:
            idem.store(idem_clean, payload_hash, out_dict)

        for k, v in rl_headers.items():
            response.headers[k] = v
        response.headers["X-Model-Version"] = decision.model_version
        response.headers["X-Policy-Version"] = decision.policy_version
        response.headers["X-Inference-Latency-Ms"] = f"{decision.latency.total_ms:.2f}"
        return out_model

    # Serve compiled Vue 3 static SPA if present
    dist_dir = cfg.frontend_dist_dir
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> Response:
            if full_path.startswith(("v1/", "healthz", "readyz", "docs", "redoc", "openapi.json")):
                return _problem_response(
                    status=404,
                    slug="not-found",
                    title="Not Found",
                    detail="API endpoint not found.",
                )
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
                return FileResponse(str(candidate))
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            return _problem_response(
                status=404,
                slug="frontend-missing",
                title="Not Found",
                detail="Frontend build not found.",
            )

    return app


app = create_app(load_settings())
