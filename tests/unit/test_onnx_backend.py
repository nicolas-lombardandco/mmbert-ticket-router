"""Unit tests for ONNX backend config validation and manifest path-traversal protection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmBert_router.config import ConfigurationError, load_settings
from mmBert_router.core.backend import ModelNotReadyError
from mmBert_router.core.policy import PolicyValidationError, load_model_manifest
from mmBert_router.infra.onnx_backend import OnnxCpuInferenceBackend


def test_config_accepts_onnx_cpu_and_rejects_bad_precision() -> None:
    s = load_settings(
        {
            "APP_ENV": "production",
            "INFERENCE_BACKEND": "onnx_cpu",
            "ONNX_PRECISION": "int8_dynamic",
        }
    )
    assert s.inference_backend == "onnx_cpu"
    assert s.onnx_precision == "int8_dynamic"

    with pytest.raises(ConfigurationError, match="ONNX_PRECISION"):
        load_settings({"INFERENCE_BACKEND": "onnx_cpu", "ONNX_PRECISION": "int4"})


def test_manifest_blocks_onnx_path_traversal(tmp_path: Path) -> None:
    bad = {
        "model_version": "v1",
        "taxonomy_version": "1.0.0",
        "base_model": "jhu-clsp/mmBERT-base",
        "weights_sha256": "a" * 64,
        "trained_at": "2026-12-19T12:00:00Z",
        "expected_heads": [
            "team",
            "priority",
            "churn_risk",
            "legal_escalation",
            "hostility_abuse",
            "language",
        ],
        "onnx_artifacts": {
            "fp32": {"filename": "../evil.onnx", "sha256": "b" * 64},
        },
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="Unsafe ONNX filename"):
        load_model_manifest(p)


def test_onnx_backend_rejects_missing_file_strict(tmp_path: Path) -> None:
    be = OnnxCpuInferenceBackend(
        model_dir=tmp_path / "nope",
        manifest_path=tmp_path / "nope" / "manifest.json",
        precision="fp32",
        strict_model_check=True,
    )
    with pytest.raises(ModelNotReadyError):
        be.load_and_warmup()
