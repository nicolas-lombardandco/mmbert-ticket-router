"""Unit tests for fail-fast environment configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from mmBert_router.config import ConfigurationError, load_settings


def test_load_settings_defaults() -> None:
    settings = load_settings({})
    assert settings.app_port == 3000
    assert settings.cpu_threads == 2
    assert settings.max_queue_depth == 4
    assert settings.max_text_chars == 4000
    assert settings.inference_backend == "mmbert_cpu"


def test_load_settings_custom_valid() -> None:
    settings = load_settings(
        {
            "APP_ENV": "development",
            "INFERENCE_BACKEND": "stub",
            "CPU_THREADS": "1",
            "MAX_QUEUE_DEPTH": "0",
            "STRICT_MODEL_CHECK": "false",
            "CORS_ALLOWED_ORIGINS": "http://localhost:5173, http://127.0.0.1:5173",
        }
    )
    assert settings.inference_backend == "stub"
    assert settings.cpu_threads == 1
    assert settings.max_queue_depth == 0
    assert settings.strict_model_check is False
    assert settings.cors_allowed_origins == ("http://localhost:5173", "http://127.0.0.1:5173")


@pytest.mark.parametrize(
    "env,match",
    [
        ({"CPU_THREADS": "0"}, "CPU_THREADS"),
        ({"CPU_THREADS": "-2"}, "CPU_THREADS"),
        ({"MAX_QUEUE_DEPTH": "-1"}, "MAX_QUEUE_DEPTH"),
        ({"MAX_TEXT_CHARS": "99999"}, "MAX_TEXT_CHARS"),
        ({"STRICT_MODEL_CHECK": "maybe"}, "STRICT_MODEL_CHECK"),
        ({"INFERENCE_BACKEND": "openai"}, "INFERENCE_BACKEND"),
        ({"APP_PORT": "not-a-number"}, "APP_PORT"),
        ({"APP_ENV": "invalid"}, "APP_ENV"),
        ({"APP_ENV": "production", "INFERENCE_BACKEND": "stub"}, "forbidden"),
    ],
)
def test_load_settings_rejects_invalid_values(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        load_settings(env)


def test_load_settings_missing_policy_file_fails_fast(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(ConfigurationError, match="ROUTING_POLICY_PATH"):
        load_settings({"ROUTING_POLICY_PATH": str(missing)}, require_policy_exists=True)
