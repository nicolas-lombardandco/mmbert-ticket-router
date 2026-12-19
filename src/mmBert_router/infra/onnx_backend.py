"""ONNX Runtime CPU inference backend — ZERO PyTorch or transformers imports at runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mmBert_router.core.backend import BackendStatus, InferenceResult, ModelNotReadyError
from mmBert_router.core.policy import load_model_manifest
from mmBert_router.infra.concurrency import BoundedAsyncExecutor
from mmBert_router.infra.postprocess import DEFAULT_PRIORITY_WEIGHTS, logits_to_prediction

logger = logging.getLogger(__name__)

ONNX_FILENAMES: dict[str, str] = {
    "fp32": "model_fp32.onnx",
    "fp16": "model_fp16.onnx",
    "int8_dynamic": "model_int8_dynamic.onnx",
    "int8_static": "model_int8_static.onnx",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OnnxCpuInferenceBackend:
    """Production CPU inference adapter powered by ONNX Runtime + Rust tokenizers.

    Key Xeon Ivy Bridge / shared-host settings:
    - intra_op_num_threads = cpu_threads (default 2)
    - inter_op_num_threads = interop_threads (default 1)
    - session.intra_op.allow_spinning = "0" (zero idle CPU burn)
    - ORT_SEQUENTIAL execution mode
    """

    def __init__(
        self,
        *,
        model_dir: Path,
        manifest_path: Path,
        precision: str = "fp32",
        cpu_threads: int = 2,
        interop_threads: int = 1,
        max_concurrent: int = 1,
        max_queue_depth: int = 4,
        queue_wait_timeout_ms: int = 1500,
        inference_timeout_ms: int = 3000,
        strict_model_check: bool = True,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if precision not in ONNX_FILENAMES:
            raise ModelNotReadyError(f"Unsupported ONNX precision: {precision!r}")
        self._model_dir = model_dir
        self._manifest_path = manifest_path
        self._precision = precision
        self._cpu_threads = cpu_threads
        self._interop_threads = interop_threads
        self._strict_model_check = strict_model_check
        self._executor = BoundedAsyncExecutor(
            max_concurrent=max_concurrent,
            max_queue_depth=max_queue_depth,
            queue_wait_timeout_ms=queue_wait_timeout_ms,
            inference_timeout_ms=inference_timeout_ms,
            circuit_breaker_threshold=circuit_breaker_threshold,
            circuit_breaker_cooldown_s=circuit_breaker_cooldown_s,
            thread_name_prefix="onnx-cpu",
            clock=clock,
        )
        self._ready = False
        self._model_version = "uninitialized"
        self._temperatures: dict[str, float] = {}
        self._priority_weights: tuple[float, ...] = DEFAULT_PRIORITY_WEIGHTS
        self._max_length = 256
        self._session: Any = None
        self._tokenizer: Any = None
        self._count_tokenizer: Any = None

    @property
    def model_version(self) -> str:
        return self._model_version

    def status(self) -> BackendStatus:
        return BackendStatus(
            ready=self._ready,
            model_version=self._model_version,
            backend_name=f"onnx_cpu_{self._precision}",
            public_fallback_active=False,
            queue_depth=self._executor.queue_depth,
            max_queue_depth=self._executor.max_queue_depth,
            circuit_state=self._executor.circuit_state,
            max_context_tokens=self._max_length,
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._count_tokenizer is not None:
            return len(self._count_tokenizer.encode(text).ids)
        words = len(text.split())
        return max(words, int(len(text) / 3.8))

    def load_and_warmup(self) -> None:
        """Load ONNX session + Rust tokenizer, verify SHA-256, and execute mandatory warmup."""
        os.environ["OMP_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        onnx_filename = ONNX_FILENAMES[self._precision]
        onnx_path = self._model_dir / onnx_filename
        if self._strict_model_check:
            if not self._manifest_path.is_file():
                raise ModelNotReadyError(f"Model manifest not found at {self._manifest_path}.")
            manifest = load_model_manifest(self._manifest_path)
            self._model_version = manifest.model_version
            self._temperatures = dict(manifest.temperatures)
            meta = manifest.onnx_artifacts.get(self._precision)
            if meta is None:
                raise ModelNotReadyError(
                    f"Manifest has no onnx_artifacts entry for precision={self._precision!r}."
                )
            onnx_filename = str(meta["filename"])
            onnx_path = self._model_dir / onnx_filename
            if not onnx_path.is_file():
                raise ModelNotReadyError(f"ONNX model file not found: {onnx_path}")
            actual_sha = _sha256_file(onnx_path)
            expected_sha = str(meta["sha256"])
            if actual_sha != expected_sha:
                raise ModelNotReadyError(
                    f"ONNX checksum mismatch for {onnx_path}: "
                    f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )
        else:
            if not onnx_path.is_file():
                raise ModelNotReadyError(f"ONNX model file not found: {onnx_path}")
            self._model_version = f"{self._model_dir.name}-{self._precision}"

        head_cfg_path = self._model_dir / "head_config.json"
        if head_cfg_path.is_file():
            head_cfg = json.loads(head_cfg_path.read_text(encoding="utf-8"))
            self._max_length = int(head_cfg.get("max_length", 256))
            self._priority_weights = tuple(
                float(x) for x in head_cfg.get("priority_weights", DEFAULT_PRIORITY_WEIGHTS)
            )

        tok_json = self._model_dir / "tokenizer" / "tokenizer.json"
        if not tok_json.is_file():
            raise ModelNotReadyError(f"Rust tokenizer file not found: {tok_json}")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        tok.enable_truncation(max_length=self._max_length)
        tok.no_padding()
        self._tokenizer = tok

        count_tok = Tokenizer.from_file(str(tok_json))
        count_tok.no_truncation()
        count_tok.no_padding()
        self._count_tokenizer = count_tok

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._cpu_threads
        opts.inter_op_num_threads = self._interop_threads
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        # Crucial on shared Xeon hosts: prevent busy-spin burning CPU when idle
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        # Mandatory warmup inference
        self._run_model_sync("Bonjour, ceci est une requête de préchauffage ONNX.")
        self._ready = True
        logger.info(
            "onnx_cpu_backend_ready",
            extra={
                "model_version": self._model_version,
                "precision": self._precision,
                "threads": self._cpu_threads,
            },
        )

    def _run_model_sync(self, text: str) -> Any:
        import numpy as np

        enc = self._tokenizer.encode(text)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        outputs = self._session.run(
            ["team_logits", "priority_logits", "flag_logits", "lang_logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        return logits_to_prediction(
            team_logits=outputs[0][0].astype(float).tolist(),
            priority_logits=outputs[1][0].astype(float).tolist(),
            flag_logits=outputs[2][0].astype(float).tolist(),
            lang_logits=outputs[3][0].astype(float).tolist(),
            temperatures=self._temperatures,
            priority_weights=self._priority_weights,
        )

    async def predict(self, text: str) -> InferenceResult:
        if not self._ready:
            raise ModelNotReadyError("ONNX CPU backend is not ready.")
        prediction, queue_wait_ms, inference_ms = await self._executor.run(
            self._run_model_sync, text
        )
        return InferenceResult(
            prediction=prediction,
            queue_wait_ms=queue_wait_ms,
            inference_ms=inference_ms,
        )

    def shutdown(self, *, wait: bool = True) -> None:
        self._ready = False
        self._executor.shutdown(wait=wait)
