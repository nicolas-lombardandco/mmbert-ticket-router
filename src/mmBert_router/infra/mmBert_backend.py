"""mmBert CPU inference backend delegating concurrency and postprocessing to shared infra."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mmBert_router.core.backend import (
    BackendStatus,
    InferenceError,
    InferenceResult,
    ModelNotReadyError,
)
from mmBert_router.core.domain import ALL_LANGUAGES, ALL_TEAMS, Language, ModelPrediction, Team
from mmBert_router.core.policy import load_model_manifest
from mmBert_router.infra.concurrency import BoundedAsyncExecutor, CircuitBreaker
from mmBert_router.infra.postprocess import DEFAULT_PRIORITY_WEIGHTS, logits_to_prediction

logger = logging.getLogger(__name__)

__all__ = ["CircuitBreaker", "mmBertCpuInferenceBackend"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_prob(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InferenceError(f"Malformed model output for {name}: {value!r}")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        raise InferenceError(f"Non-finite model output for {name}: {value!r}")
    return max(0.0, min(1.0, fval))


def _translate_raw_outputs(raw: dict[str, Any]) -> ModelPrediction:
    """Validate and translate a pre-computed probability dict (used by injected predict_fn)."""
    try:
        raw_teams = raw["team_probs"]
        if not isinstance(raw_teams, dict):
            raise InferenceError("team_probs missing or not a dict")
        team_probs: dict[Team, float] = {
            t: _safe_prob(raw_teams[t.value], f"team_probs.{t.value}") for t in ALL_TEAMS
        }
        t_sum = sum(team_probs.values())
        if t_sum <= 0:
            raise InferenceError("team_probs sum is <= 0")
        team_probs = {t: round(v / t_sum, 6) for t, v in team_probs.items()}

        raw_langs = raw["language_probs"]
        if not isinstance(raw_langs, dict):
            raise InferenceError("language_probs missing or not a dict")
        lang_probs: dict[Language, float] = {
            lang: _safe_prob(raw_langs[lang.value], f"language_probs.{lang.value}")
            for lang in ALL_LANGUAGES
        }
        l_sum = sum(lang_probs.values())
        if l_sum <= 0:
            raise InferenceError("language_probs sum is <= 0")
        lang_probs = {lang: round(v / l_sum, 6) for lang, v in lang_probs.items()}

        return ModelPrediction(
            team_probs=team_probs,
            priority_score=_safe_prob(raw["priority_score"], "priority_score"),
            churn_risk_prob=_safe_prob(raw["churn_risk_prob"], "churn_risk_prob"),
            legal_escalation_prob=_safe_prob(raw["legal_escalation_prob"], "legal_escalation_prob"),
            hostility_abuse_prob=_safe_prob(raw["hostility_abuse_prob"], "hostility_abuse_prob"),
            language_probs=lang_probs,
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, InferenceError):
            raise
        raise InferenceError(f"Failed to translate model output: {exc}") from exc


class mmBertCpuInferenceBackend:
    """Production PyTorch CPU inference adapter backed by BoundedAsyncExecutor & postprocess."""

    def __init__(
        self,
        *,
        model_dir: Path,
        manifest_path: Path,
        cpu_threads: int = 2,
        interop_threads: int = 1,
        max_concurrent: int = 1,
        max_queue_depth: int = 4,
        queue_wait_timeout_ms: int = 1500,
        inference_timeout_ms: int = 3000,
        strict_model_check: bool = True,
        allow_public_fallback: bool = False,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_cooldown_s: float = 30.0,
        predict_fn: Callable[[str], dict[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model_dir = model_dir
        self._manifest_path = manifest_path
        self._cpu_threads = cpu_threads
        self._interop_threads = interop_threads
        self._strict_model_check = strict_model_check
        self._allow_public_fallback = allow_public_fallback

        self._executor = BoundedAsyncExecutor(
            max_concurrent=max_concurrent,
            max_queue_depth=max_queue_depth,
            queue_wait_timeout_ms=queue_wait_timeout_ms,
            inference_timeout_ms=inference_timeout_ms,
            circuit_breaker_threshold=circuit_breaker_threshold,
            circuit_breaker_cooldown_s=circuit_breaker_cooldown_s,
            thread_name_prefix="mmBert-cpu",
            clock=clock,
        )

        self._ready = False
        self._model_version = "uninitialized"
        self._public_fallback_active = False
        self._temperatures: dict[str, float] = {}
        self._priority_weights: tuple[float, ...] = DEFAULT_PRIORITY_WEIGHTS
        self._predict_fn: Callable[[str], dict[str, Any]] | None = predict_fn
        self._model_obj: Any = None
        self._tokenizer_obj: Any = None
        self._head_config: dict[str, Any] = {}

    @property
    def model_version(self) -> str:
        return self._model_version

    def status(self) -> BackendStatus:
        return BackendStatus(
            ready=self._ready,
            model_version=self._model_version,
            backend_name="mmbert_cpu",
            public_fallback_active=self._public_fallback_active,
            queue_depth=self._executor.queue_depth,
            max_queue_depth=self._executor.max_queue_depth,
            circuit_state=self._executor.circuit_state,
            max_context_tokens=int(self._head_config.get("max_length", 256)),
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer_obj is not None:
            enc = self._tokenizer_obj(text, truncation=False, add_special_tokens=True)
            ids = enc.get("input_ids", []) if isinstance(enc, dict) else []
            return len(ids)
        words = len(text.split())
        return max(words, int(len(text) / 3.8))

    def _pin_cpu_threads(self) -> None:
        os.environ["OMP_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(self._cpu_threads)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        try:
            import torch

            torch.set_num_threads(self._cpu_threads)
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(self._interop_threads)
            logger.info(
                "cpu_threads_pinned",
                extra={"torch_threads": torch.get_num_threads(), "target": self._cpu_threads},
            )
        except ImportError:
            logger.warning("torch_not_installed_during_pin")

    def load_and_warmup(self) -> None:
        """Synchronously load checkpoint, verify SHA-256, pin CPU threads, and run warmup."""
        self._pin_cpu_threads()

        if self._predict_fn is not None:
            self._model_version = "injected-mmbert-cpu"
            _translate_raw_outputs(self._predict_fn("Warmup check ticket."))
            self._ready = True
            return

        weights_file = self._model_dir / "model.safetensors"
        if not self._model_dir.is_dir() or not weights_file.is_file():
            raise ModelNotReadyError(
                f"Fine-tuned checkpoint not found at {weights_file}. "
                "Set INFERENCE_BACKEND=stub for dev/CI or mount the model volume."
            )

        if self._strict_model_check:
            if not self._manifest_path.is_file():
                raise ModelNotReadyError(f"Model manifest not found at {self._manifest_path}.")
            manifest = load_model_manifest(self._manifest_path)
            actual_sha = _sha256_file(weights_file)
            if actual_sha != manifest.weights_sha256:
                raise ModelNotReadyError(
                    f"Model checksum mismatch for {weights_file}: "
                    f"expected {manifest.weights_sha256[:12]}..., got {actual_sha[:12]}..."
                )
            self._model_version = manifest.model_version
            self._temperatures = dict(manifest.temperatures)
        else:
            self._model_version = self._model_dir.name

        self._load_finetuned_multitask_checkpoint(self._model_dir)
        self._run_model_sync("Bonjour, ceci est une requête de préchauffage système.")
        self._ready = True
        logger.info("mmbert_cpu_backend_ready", extra={"model_version": self._model_version})

    def _load_finetuned_multitask_checkpoint(self, model_dir: Path) -> None:
        """Load mmBERT-base multi-head fine-tuned checkpoint in read-only eval mode on CPU."""
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from mmBert_router.infra.model_arch import build_model_from_head_config

        meta_path = model_dir / "head_config.json"
        if not meta_path.is_file():
            raise ModelNotReadyError(f"Missing head_config.json in {model_dir}.")
        self._head_config = json.loads(meta_path.read_text(encoding="utf-8"))
        self._priority_weights = tuple(
            float(x) for x in self._head_config.get("priority_weights", DEFAULT_PRIORITY_WEIGHTS)
        )

        encoder_dir = model_dir / "encoder"
        tok_dir = model_dir / "tokenizer"
        self._tokenizer_obj = AutoTokenizer.from_pretrained(str(tok_dir))

        enc_cfg = AutoConfig.from_pretrained(str(encoder_dir))
        encoder = AutoModel.from_config(enc_cfg)  # type: ignore[no-untyped-call]
        try:
            model = build_model_from_head_config(encoder, self._head_config)
        except (KeyError, ValueError) as exc:
            raise ModelNotReadyError(f"Invalid head_config.json: {exc}") from exc

        state = load_file(str(model_dir / "model.safetensors"), device="cpu")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ModelNotReadyError(
                f"Checkpoint architecture mismatch with head_config.json: {exc}"
            ) from exc
        model.eval()
        self._model_obj = model

    def _run_model_sync(self, text: str) -> ModelPrediction:
        if self._predict_fn is not None:
            return _translate_raw_outputs(self._predict_fn(text))
        import torch

        max_len = int(self._head_config.get("max_length", 256))
        encoded = self._tokenizer_obj(
            text,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_tensors="pt",
        )
        with torch.inference_mode():
            out = self._model_obj(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            return logits_to_prediction(
                team_logits=out["team"][0].float().tolist(),
                priority_logits=out["priority"][0].float().tolist(),
                flag_logits=out["flags"][0].float().tolist(),
                lang_logits=out["lang"][0].float().tolist(),
                temperatures=self._temperatures,
                priority_weights=self._priority_weights,
            )

    async def predict(self, text: str) -> InferenceResult:
        if not self._ready:
            raise ModelNotReadyError("Inference backend is not ready.")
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
