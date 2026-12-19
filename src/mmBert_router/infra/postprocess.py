"""Shared pure-Python logits -> ModelPrediction postprocessing (zero PyTorch/ONNX dependency)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from mmBert_router.core.backend import InferenceError
from mmBert_router.core.domain import ALL_LANGUAGES, ALL_TEAMS, Language, ModelPrediction, Team

DEFAULT_PRIORITY_WEIGHTS: tuple[float, float, float, float] = (0.92, 0.68, 0.42, 0.15)
FLAG_TEMP_KEYS: tuple[str, str, str] = ("churn_risk", "legal_escalation", "hostility_abuse")


def _validate_finite_float(val: float, name: str) -> float:
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        raise InferenceError(f"Non-finite logit value in {name}: {val!r}")
    return fval


def _validate_temperature(temp: float, name: str) -> float:
    t = float(temp)
    if math.isnan(t) or math.isinf(t) or t <= 0.0:
        raise InferenceError(f"Invalid temperature for {name}: {temp!r} (must be > 0)")
    return t


def softmax_with_temperature(
    logits: Sequence[float], temperature: float = 1.0, *, name: str = "head"
) -> list[float]:
    """Numerically stable temperature-scaled softmax with strict NaN/Inf/temperature validation."""
    if not logits:
        raise InferenceError(f"Empty logits sequence for {name}.")
    t = _validate_temperature(temperature, name)
    scaled = [_validate_finite_float(x, name) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-60.0, min(60.0, x - m))) for x in scaled]
    total = sum(exps)
    if total <= 0.0 or math.isnan(total) or math.isinf(total):
        raise InferenceError(f"Invalid softmax normalizer for {name}.")
    return [e / total for e in exps]


def sigmoid_with_temperature(
    logit: float, temperature: float = 1.0, *, name: str = "flag"
) -> float:
    """Numerically stable temperature-scaled sigmoid with strict validation."""
    t = _validate_temperature(temperature, name)
    x = max(-50.0, min(50.0, _validate_finite_float(logit, name) / t))
    return 1.0 / (1.0 + math.exp(-x))


def logits_to_prediction(
    *,
    team_logits: Sequence[float],
    priority_logits: Sequence[float],
    flag_logits: Sequence[float],
    lang_logits: Sequence[float],
    temperatures: dict[str, float] | None = None,
    priority_weights: Sequence[float] = DEFAULT_PRIORITY_WEIGHTS,
) -> ModelPrediction:
    """Convert raw multi-head logits into a validated domain ModelPrediction.

    Shared identically by both PyTorch and ONNX Runtime CPU backends to guarantee
    bit-for-bit identical calibration and ordinal priority scoring.
    """
    if len(team_logits) != len(ALL_TEAMS):
        raise InferenceError(f"Expected {len(ALL_TEAMS)} team logits, got {len(team_logits)}.")
    if len(priority_logits) != len(priority_weights):
        raise InferenceError(
            f"Expected {len(priority_weights)} priority logits, got {len(priority_logits)}."
        )
    if len(flag_logits) != len(FLAG_TEMP_KEYS):
        raise InferenceError(f"Expected {len(FLAG_TEMP_KEYS)} flag logits, got {len(flag_logits)}.")
    if len(lang_logits) != len(ALL_LANGUAGES):
        raise InferenceError(
            f"Expected {len(ALL_LANGUAGES)} language logits, got {len(lang_logits)}."
        )

    temps = temperatures or {}
    default_flag_t = temps.get("flags", 1.0)

    team_probs_vec = softmax_with_temperature(team_logits, temps.get("team", 1.0), name="team")
    prio_probs_vec = softmax_with_temperature(
        priority_logits, temps.get("priority", 1.0), name="priority"
    )
    flag_probs = [
        sigmoid_with_temperature(logit, temps.get(key, default_flag_t), name=f"flag.{key}")
        for logit, key in zip(flag_logits, FLAG_TEMP_KEYS, strict=True)
    ]
    lang_probs_vec = softmax_with_temperature(
        lang_logits, temps.get("language", 1.0), name="language"
    )

    # Round cleanly and keep probability sum strictly near 1.0
    team_probs: dict[Team, float] = {
        t: round(p, 6) for t, p in zip(ALL_TEAMS, team_probs_vec, strict=True)
    }
    lang_probs: dict[Language, float] = {
        lang: round(p, 6) for lang, p in zip(ALL_LANGUAGES, lang_probs_vec, strict=True)
    }
    priority_score = max(
        0.0,
        min(1.0, sum(p * float(w) for p, w in zip(prio_probs_vec, priority_weights, strict=True))),
    )

    return ModelPrediction(
        team_probs=team_probs,
        priority_score=round(priority_score, 6),
        churn_risk_prob=round(flag_probs[0], 6),
        legal_escalation_prob=round(flag_probs[1], 6),
        hostility_abuse_prob=round(flag_probs[2], 6),
        language_probs=lang_probs,
    )
