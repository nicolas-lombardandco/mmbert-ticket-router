"""Environment configuration loader with strict fail-fast validation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ABSOLUTE_MAX_TEXT_CHARS = 10_000
ABSOLUTE_MAX_BODY_BYTES = 102_400
ABSOLUTE_MAX_CPU_THREADS = 16


class ConfigurationError(ValueError):
    """Raised when an environment variable is missing, malformed, or out of bounds."""


def _parse_str(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key, default).strip()
    if not value:
        raise ConfigurationError(f"{key} must not be empty.")
    return value


def _parse_int(
    env: Mapping[str, str],
    key: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        val = default
    else:
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ConfigurationError(f"{key} must be an integer, got {raw!r}.") from exc
    if min_value is not None and val < min_value:
        raise ConfigurationError(f"{key} must be >= {min_value}, got {val}.")
    if max_value is not None and val > max_value:
        raise ConfigurationError(f"{key} must be <= {max_value}, got {val}.")
    return val


def _parse_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(
        f"{key} must be a boolean (true/false/1/0/yes/no/on/off), got {raw!r}."
    )


def _parse_csv(env: Mapping[str, str], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ConfigurationError(f"{key} must contain at least one entry.")
    return items


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Immutable validated application settings."""

    app_host: str = "0.0.0.0"  # noqa: S104
    app_port: int = 3000
    app_env: str = "production"
    log_level: str = "INFO"
    cors_allowed_origins: tuple[str, ...] = ("https://mmbert-ticket-router-r-d.lombardandco.fr",)

    routing_policy_path: Path = Path("config/routing_policy.json")
    hygiene_rules_path: Path = Path("config/hygiene_rules.json")
    guardrail_rules_path: Path = Path("config/guardrail_rules.json")
    finops_catalog_path: Path = Path("config/finops_catalog.json")
    hygiene_enabled: bool = True
    examples_path: Path = Path("config/examples.json")
    benchmarks_path: Path = Path("artifacts/benchmarks.json")
    sqlite_db_path: Path = Path("data/telemetry.db")
    metrics_retention_days: int = 30

    max_text_chars: int = 4000
    max_body_bytes: int = 16_384
    max_model_tokens: int = 256
    max_input_tokens: int | None = None
    over_limit_policy: str = "truncate"
    truncation_head_ratio: float = 0.75
    trusted_proxies: tuple[str, ...] = (
        "127.0.0.1",
        "::1",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
    )

    inference_backend: str = "mmbert_cpu"
    onnx_precision: str = "fp32"
    model_dir: Path = Path("models/mmBert-ticket-router-v1")
    model_manifest_path: Path = Path("models/mmBert-ticket-router-v1/manifest.json")
    strict_model_check: bool = True
    allow_public_fallback: bool = False

    cpu_threads: int = 2
    interop_threads: int = 1
    max_concurrent_inferences: int = 1
    max_queue_depth: int = 4
    queue_wait_timeout_ms: int = 1500
    inference_timeout_ms: int = 3000

    circuit_breaker_threshold: int = 5
    circuit_breaker_cooldown_s: int = 30

    cache_max_entries: int = 64
    cache_ttl_seconds: int = 600

    rate_limit_per_minute: int = 20
    rate_limit_burst: int = 5
    rate_limit_max_clients: int = 4096

    idempotency_max_keys: int = 500
    idempotency_ttl_seconds: int = 300

    shutdown_drain_seconds: int = 5
    frontend_dist_dir: Path = Path("frontend/dist")

    def __post_init__(self) -> None:
        if self.inference_backend not in {"stub", "mmbert_cpu", "onnx_cpu"}:
            raise ConfigurationError(
                f"INFERENCE_BACKEND must be 'stub', 'mmbert_cpu', or 'onnx_cpu', "
                f"got {self.inference_backend!r}."
            )
        if self.onnx_precision not in {"fp32", "fp16", "int8_dynamic", "int8_static"}:
            raise ConfigurationError(
                f"ONNX_PRECISION must be one of fp32/fp16/int8_dynamic/int8_static, "
                f"got {self.onnx_precision!r}."
            )
        if self.app_env == "production" and self.inference_backend == "stub":
            raise ConfigurationError(
                "INFERENCE_BACKEND='stub' is forbidden when APP_ENV='production'. "
                "Use APP_ENV='development' or 'test' for stub mode."
            )
        if self.app_env not in {"development", "test", "staging", "production"}:
            raise ConfigurationError(
                f"APP_ENV must be one of development/test/staging/production, got {self.app_env!r}."
            )
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigurationError(f"LOG_LEVEL invalid: {self.log_level!r}.")
        if self.rate_limit_burst < 1:
            raise ConfigurationError("RATE_LIMIT_BURST must be >= 1.")
        if self.over_limit_policy not in {"truncate", "reject"}:
            raise ConfigurationError(
                f"OVER_LIMIT_POLICY must be 'truncate' or 'reject', got {self.over_limit_policy!r}."
            )
        if not (0.1 <= self.truncation_head_ratio <= 0.9):
            raise ConfigurationError(
                f"TRUNCATION_HEAD_RATIO must be in [0.1, 0.9], got {self.truncation_head_ratio}."
            )
        if self.max_input_tokens is not None and self.max_input_tokens < 1:
            raise ConfigurationError(
                f"MAX_INPUT_TOKENS must be >= 1 when set, got {self.max_input_tokens}."
            )


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    require_policy_exists: bool = False,
) -> AppSettings:
    """Load and validate application settings from environment variables."""
    source = os.environ if env is None else env

    settings = AppSettings(
        app_host=_parse_str(source, "APP_HOST", "0.0.0.0"),  # noqa: S104
        app_port=_parse_int(source, "APP_PORT", 3000, min_value=1, max_value=65535),
        app_env=_parse_str(source, "APP_ENV", "production").lower(),
        log_level=_parse_str(source, "LOG_LEVEL", "INFO").upper(),
        cors_allowed_origins=_parse_csv(
            source,
            "CORS_ALLOWED_ORIGINS",
            ("https://mmbert-ticket-router-r-d.lombardandco.fr",),
        ),
        routing_policy_path=Path(
            _parse_str(source, "ROUTING_POLICY_PATH", "config/routing_policy.json")
        ),
        hygiene_rules_path=Path(
            _parse_str(source, "HYGIENE_RULES_PATH", "config/hygiene_rules.json")
        ),
        guardrail_rules_path=Path(
            _parse_str(source, "GUARDRAIL_RULES_PATH", "config/guardrail_rules.json")
        ),
        finops_catalog_path=Path(
            _parse_str(source, "FINOPS_CATALOG_PATH", "config/finops_catalog.json")
        ),
        hygiene_enabled=_parse_bool(source, "HYGIENE_ENABLED", True),
        examples_path=Path(_parse_str(source, "EXAMPLES_PATH", "config/examples.json")),
        benchmarks_path=Path(_parse_str(source, "BENCHMARKS_PATH", "artifacts/benchmarks.json")),
        sqlite_db_path=Path(_parse_str(source, "SQLITE_DB_PATH", "data/telemetry.db")),
        metrics_retention_days=_parse_int(
            source, "METRICS_RETENTION_DAYS", 30, min_value=1, max_value=3650
        ),
        max_text_chars=_parse_int(
            source, "MAX_TEXT_CHARS", 4000, min_value=10, max_value=ABSOLUTE_MAX_TEXT_CHARS
        ),
        max_body_bytes=_parse_int(
            source, "MAX_BODY_BYTES", 16_384, min_value=256, max_value=ABSOLUTE_MAX_BODY_BYTES
        ),
        max_model_tokens=_parse_int(source, "MAX_MODEL_TOKENS", 256, min_value=32, max_value=2048),
        trusted_proxies=_parse_csv(
            source,
            "TRUSTED_PROXIES",
            ("127.0.0.1", "::1", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"),
        ),
        inference_backend=_parse_str(source, "INFERENCE_BACKEND", "mmbert_cpu").lower(),
        onnx_precision=_parse_str(source, "ONNX_PRECISION", "fp32").lower(),
        model_dir=Path(_parse_str(source, "MODEL_DIR", "models/mmBert-ticket-router-v1")),
        model_manifest_path=Path(
            _parse_str(
                source,
                "MODEL_MANIFEST_PATH",
                "models/mmBert-ticket-router-v1/manifest.json",
            )
        ),
        strict_model_check=_parse_bool(source, "STRICT_MODEL_CHECK", True),
        allow_public_fallback=_parse_bool(source, "ALLOW_PUBLIC_FALLBACK", False),
        cpu_threads=_parse_int(
            source, "CPU_THREADS", 2, min_value=1, max_value=ABSOLUTE_MAX_CPU_THREADS
        ),
        interop_threads=_parse_int(source, "INTEROP_THREADS", 1, min_value=1, max_value=4),
        max_concurrent_inferences=_parse_int(
            source, "MAX_CONCURRENT_INFERENCES", 1, min_value=1, max_value=8
        ),
        max_queue_depth=_parse_int(source, "MAX_QUEUE_DEPTH", 4, min_value=0, max_value=128),
        queue_wait_timeout_ms=_parse_int(
            source, "QUEUE_WAIT_TIMEOUT_MS", 1500, min_value=50, max_value=30_000
        ),
        inference_timeout_ms=_parse_int(
            source, "INFERENCE_TIMEOUT_MS", 3000, min_value=100, max_value=60_000
        ),
        circuit_breaker_threshold=_parse_int(
            source, "CIRCUIT_BREAKER_THRESHOLD", 5, min_value=1, max_value=100
        ),
        circuit_breaker_cooldown_s=_parse_int(
            source, "CIRCUIT_BREAKER_COOLDOWN_S", 30, min_value=1, max_value=3600
        ),
        cache_max_entries=_parse_int(source, "CACHE_MAX_ENTRIES", 64, min_value=0, max_value=4096),
        cache_ttl_seconds=_parse_int(
            source, "CACHE_TTL_SECONDS", 600, min_value=0, max_value=86_400
        ),
        rate_limit_per_minute=_parse_int(
            source, "RATE_LIMIT_PER_MINUTE", 20, min_value=1, max_value=10_000
        ),
        rate_limit_burst=_parse_int(source, "RATE_LIMIT_BURST", 5, min_value=1, max_value=1000),
        rate_limit_max_clients=_parse_int(
            source, "RATE_LIMIT_MAX_CLIENTS", 4096, min_value=16, max_value=100_000
        ),
        idempotency_max_keys=_parse_int(
            source, "IDEMPOTENCY_MAX_KEYS", 500, min_value=0, max_value=50_000
        ),
        idempotency_ttl_seconds=_parse_int(
            source, "IDEMPOTENCY_TTL_SECONDS", 300, min_value=1, max_value=86_400
        ),
        shutdown_drain_seconds=_parse_int(
            source, "SHUTDOWN_DRAIN_SECONDS", 5, min_value=1, max_value=60
        ),
        frontend_dist_dir=Path(_parse_str(source, "FRONTEND_DIST_DIR", "frontend/dist")),
        max_input_tokens=(
            _parse_int(source, "MAX_INPUT_TOKENS", 1024, min_value=1, max_value=8192)
            if source.get("MAX_INPUT_TOKENS", "").strip()
            else None
        ),
        over_limit_policy=_parse_str(source, "OVER_LIMIT_POLICY", "truncate").lower(),
        truncation_head_ratio=float(_parse_str(source, "TRUNCATION_HEAD_RATIO", "0.75")),
    )

    if require_policy_exists and not settings.routing_policy_path.is_file():
        raise ConfigurationError(
            f"ROUTING_POLICY_PATH does not exist: {settings.routing_policy_path}"
        )

    return settings
