"""HybridTicketRouter: orchestrates Stage 1A -> Cache -> Stage 1B -> Stage 2 -> Stage 3."""

from __future__ import annotations

import time
import uuid
from dataclasses import replace

from mmBert_router.core.arbiter import arbitrate_decision
from mmBert_router.core.backend import (
    CircuitOpenError,
    InferenceBackend,
    InferenceError,
    InferenceTimeoutError,
    ModelNotReadyError,
    QueueFullError,
)
from mmBert_router.core.cache import BoundedDecisionCache, compute_cache_key
from mmBert_router.core.domain import (
    DecisionStage,
    ExecutionMode,
    LatencyBreakdown,
    TriageDecision,
)
from mmBert_router.core.guardrails import GuardrailRuleSet, evaluate_guardrail_rules
from mmBert_router.core.hygiene import HygieneRules, apply_hygiene
from mmBert_router.core.normalizer import preprocess_ticket
from mmBert_router.core.policy import RoutingPolicy
from mmBert_router.core.rules import (
    build_stage1_decision,
    build_stage1_fallback_decision,
    evaluate_stage1_rules,
)


class TokenLimitExceededError(ValueError):
    """Raised when OVER_LIMIT_POLICY='reject' and effective_tokens > max_input_tokens."""

    def __init__(self, raw_tokens: int, effective_tokens: int, max_input_tokens: int) -> None:
        self.raw_tokens = raw_tokens
        self.effective_tokens = effective_tokens
        self.max_input_tokens = max_input_tokens
        super().__init__(
            f"Ticket exceeds maximum context of {max_input_tokens} tokens "
            f"(raw={raw_tokens}, effective={effective_tokens})."
        )


class HybridTicketRouter:
    """Thread-safe / async-safe 3-stage hybrid triage orchestrator."""

    def __init__(
        self,
        *,
        policy: RoutingPolicy,
        backend: InferenceBackend,
        cache: BoundedDecisionCache | None = None,
        max_model_tokens: int = 512,
        over_limit_policy: str = "truncate",
        truncation_head_ratio: float = 0.75,
        hygiene_enabled: bool = True,
        hygiene_rules: HygieneRules | None = None,
        guardrail_rules: GuardrailRuleSet | None = None,
    ) -> None:
        self._policy = policy
        self._backend = backend
        self._cache = cache or BoundedDecisionCache(max_entries=64, ttl_seconds=600.0)
        self._max_model_tokens = max_model_tokens
        self._over_limit_policy = over_limit_policy
        self._truncation_head_ratio = truncation_head_ratio
        self._hygiene_enabled = hygiene_enabled
        self._hygiene_rules = hygiene_rules
        self._guardrail_rules = guardrail_rules

    @property
    def policy(self) -> RoutingPolicy:
        return self._policy

    @property
    def backend(self) -> InferenceBackend:
        return self._backend

    @property
    def cache(self) -> BoundedDecisionCache:
        return self._cache

    async def triage(
        self,
        raw_text: str,
        *,
        request_id: str | None = None,
        execution_mode: ExecutionMode = ExecutionMode.STANDARD,
        bypass_cache: bool = False,
    ) -> TriageDecision:
        """Execute the full hybrid triage pipeline on a raw ticket text."""
        req_id = request_id or str(uuid.uuid4())
        t0 = time.perf_counter()

        # Stage 1A: Normalization, PII hygiene, configurable email hygiene & token counting
        ticket = preprocess_ticket(raw_text, max_model_tokens=self._max_model_tokens)
        hyg = apply_hygiene(
            ticket.full_cleaned_text,
            self._hygiene_rules,
            enabled=self._hygiene_enabled,
        )
        raw_tokens = self._backend.count_tokens(ticket.full_cleaned_text)
        effective_tokens = self._backend.count_tokens(hyg.cleaned_text)
        if self._over_limit_policy == "reject" and effective_tokens > self._max_model_tokens:
            raise TokenLimitExceededError(
                raw_tokens=raw_tokens,
                effective_tokens=effective_tokens,
                max_input_tokens=self._max_model_tokens,
            )
        model_input_text = hyg.cleaned_text
        if effective_tokens > self._max_model_tokens:
            # Configurable head+tail truncation on cleaned text
            max_chars = int(self._max_model_tokens * 3.8)
            head_chars = int(max_chars * self._truncation_head_ratio)
            tail_chars = max(0, max_chars - head_chars)
            head = model_input_text[:head_chars].rsplit(" ", 1)[0].strip()
            tail = model_input_text[-tail_chars:].split(" ", 1)[-1].strip() if tail_chars else ""
            model_input_text = f"{head} ... {tail}".strip() if tail else head
        t_s1a = time.perf_counter()

        cache_key = compute_cache_key(
            model_input_text,
            policy_version=self._policy.policy_version,
            model_version=self._backend.model_version,
        )

        # Bounded LRU+TTL cache check (SHA-256 keyed)
        if not bypass_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return replace(
                    cached,
                    request_id=req_id,
                    pii_types_detected=ticket.detected_pii_types,
                    input_truncated=effective_tokens > self._max_model_tokens,
                    input_tokens=raw_tokens,
                    effective_tokens=effective_tokens,
                    max_input_tokens=self._max_model_tokens,
                    hygiene_applied=hyg.hygiene_applied,
                    latency=LatencyBreakdown(
                        stage1_ms=round((t_s1a - t0) * 1000.0, 3),
                        queue_wait_ms=0.0,
                        stage2_ms=0.0,
                        stage3_ms=0.0,
                        total_ms=total_ms,
                        cache_hit=True,
                    ),
                )

        # Stage 1B: Configurable guardrails on hygiene-cleaned MAIN body (no trailing disclaimer)
        guardrail_target = hyg.main_body or hyg.cleaned_text
        hit = (
            evaluate_guardrail_rules(guardrail_target, self._guardrail_rules)
            if self._guardrail_rules is not None
            else evaluate_stage1_rules(guardrail_target)
        )
        t_s1b = time.perf_counter()
        stage1_ms = (t_s1b - t0) * 1000.0

        if hit is not None and hit.short_circuit:
            decision = build_stage1_decision(
                request_id=req_id,
                ticket=ticket,
                hit=hit,
                model_version=self._backend.model_version,
                policy=self._policy,
                stage1_ms=stage1_ms,
            )
            decision = replace(
                decision,
                input_truncated=effective_tokens > self._max_model_tokens,
                input_tokens=raw_tokens,
                effective_tokens=effective_tokens,
                max_input_tokens=self._max_model_tokens,
                hygiene_applied=hyg.hygiene_applied,
            )
            self._cache.set(cache_key, decision)
            return decision

        # Stage 2: Neural inference via InferenceBackend (ONNX CPU, PyTorch CPU, or Stub)
        try:
            result = await self._backend.predict(model_input_text)
        except (
            QueueFullError,
            InferenceTimeoutError,
            CircuitOpenError,
            ModelNotReadyError,
            InferenceError,
        ) as exc:
            if execution_mode == ExecutionMode.DETERMINISTIC_FALLBACK_ALLOWED:
                return build_stage1_fallback_decision(
                    request_id=req_id,
                    ticket=ticket,
                    model_version=self._backend.model_version,
                    policy=self._policy,
                    stage1_ms=stage1_ms,
                    queue_wait_ms=0.0,
                    fallback_note=f"stage2_unavailable:{type(exc).__name__}",
                )
            raise

        # Stage 3: Deterministic arbitration, confidence gating, and escalation
        backend_name = self._backend.status().backend_name
        backend_stage = (
            DecisionStage.STAGE_2_STUB_DEV
            if backend_name == "stub"
            else DecisionStage.STAGE_2_MMBERT_NEURAL
        )
        t_s3_start = time.perf_counter()
        decision = arbitrate_decision(
            request_id=req_id,
            ticket=ticket,
            prediction=result.prediction,
            model_version=self._backend.model_version,
            policy=self._policy,
            stage1_ms=stage1_ms,
            queue_wait_ms=result.queue_wait_ms,
            stage2_ms=result.inference_ms,
            stage3_ms=0.0,
            stage=backend_stage,
            inference_backend=backend_name,
        )
        exact_stage3_ms = round((time.perf_counter() - t_s3_start) * 1000.0, 3)
        exact_total_ms = round(
            stage1_ms + result.queue_wait_ms + result.inference_ms + exact_stage3_ms, 3
        )
        decision = replace(
            decision,
            input_truncated=effective_tokens > self._max_model_tokens,
            input_tokens=raw_tokens,
            effective_tokens=effective_tokens,
            max_input_tokens=self._max_model_tokens,
            hygiene_applied=hyg.hygiene_applied,
            latency=LatencyBreakdown(
                stage1_ms=round(stage1_ms, 3),
                queue_wait_ms=round(result.queue_wait_ms, 3),
                stage2_ms=round(result.inference_ms, 3),
                stage3_ms=exact_stage3_ms,
                total_ms=exact_total_ms,
                cache_hit=False,
            ),
        )
        self._cache.set(cache_key, decision)
        return decision
