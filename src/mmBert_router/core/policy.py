"""Versioned RoutingPolicy and ModelManifest schemas and validators."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmBert_router.core.domain import ALL_TEAMS, TAXONOMY_VERSION, DomainValidationError, Team


class PolicyValidationError(ValueError):
    """Raised when a RoutingPolicy or ModelManifest file is invalid."""


def _require_unit_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyValidationError(f"{name} must be a number, got {value!r}.")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval) or fval < 0.0 or fval > 1.0:
        raise PolicyValidationError(f"{name} must be in [0.0, 1.0], got {fval}.")
    return fval


@dataclass(frozen=True, slots=True)
class PriorityThresholds:
    """Strictly increasing ordinal score boundaries mapping [0, 1] -> P4/P3/P2/P1."""

    p3_min: float
    p2_min: float
    p1_min: float

    def __post_init__(self) -> None:
        _require_unit_float("priority_thresholds.p3_min", self.p3_min)
        _require_unit_float("priority_thresholds.p2_min", self.p2_min)
        _require_unit_float("priority_thresholds.p1_min", self.p1_min)
        if not (0.0 < self.p3_min < self.p2_min < self.p1_min < 1.0):
            raise PolicyValidationError(
                "priority_thresholds must satisfy 0 < p3_min < p2_min < p1_min < 1, "
                f"got ({self.p3_min}, {self.p2_min}, {self.p1_min})."
            )


@dataclass(frozen=True, slots=True)
class FlagThresholds:
    churn_risk: float
    legal_escalation: float
    hostility_abuse: float

    def __post_init__(self) -> None:
        _require_unit_float("flag_thresholds.churn_risk", self.churn_risk)
        _require_unit_float("flag_thresholds.legal_escalation", self.legal_escalation)
        _require_unit_float("flag_thresholds.hostility_abuse", self.hostility_abuse)


@dataclass(frozen=True, slots=True)
class RoutingPolicy:
    """Declarative versioned policy decoupled from model weights."""

    policy_version: str
    taxonomy_version: str
    team_confidence_thresholds: dict[Team, float]
    min_top_margin: float
    min_language_confidence: float
    flag_thresholds: FlagThresholds
    priority_thresholds: PriorityThresholds
    escalate_on_p1: bool = True
    escalate_on_legal: bool = True
    escalate_on_hostility: bool = True
    escalate_on_critical_security: bool = True

    def __post_init__(self) -> None:
        if not self.policy_version.strip():
            raise PolicyValidationError("policy_version must not be empty.")
        if self.taxonomy_version != TAXONOMY_VERSION:
            raise PolicyValidationError(
                f"taxonomy_version mismatch: expected {TAXONOMY_VERSION!r}, "
                f"got {self.taxonomy_version!r}."
            )
        expected = set(ALL_TEAMS)
        actual = set(self.team_confidence_thresholds.keys())
        if actual != expected:
            missing = expected - actual
            extra = actual - expected
            raise PolicyValidationError(
                "team_confidence_thresholds must cover all 6 teams. "
                f"missing={missing}, extra={extra}"
            )
        for team, threshold in self.team_confidence_thresholds.items():
            _require_unit_float(f"team_confidence_thresholds.{team.value}", threshold)
        _require_unit_float("min_top_margin", self.min_top_margin)
        _require_unit_float("min_language_confidence", self.min_language_confidence)


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Immutable metadata accompanying a fine-tuned checkpoint (PyTorch and/or ONNX)."""

    model_version: str
    taxonomy_version: str
    base_model: str
    weights_sha256: str
    trained_at: str
    train_examples: int
    val_examples: int
    test_examples: int
    temperatures: dict[str, float]
    expected_heads: tuple[str, ...]
    onnx_artifacts: dict[str, dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.onnx_artifacts is None:
            object.__setattr__(self, "onnx_artifacts", {})
        if not self.model_version.strip():
            raise PolicyValidationError("model_version must not be empty.")
        if self.taxonomy_version != TAXONOMY_VERSION:
            raise PolicyValidationError(
                f"Model taxonomy_version {self.taxonomy_version!r} "
                f"!= expected {TAXONOMY_VERSION!r}."
            )
        if not self.weights_sha256 or len(self.weights_sha256) < 32:
            raise PolicyValidationError("weights_sha256 must be a valid hex digest (>= 32 chars).")
        required_heads = {
            "team",
            "priority",
            "churn_risk",
            "legal_escalation",
            "hostility_abuse",
            "language",
        }
        if not required_heads.issubset(set(self.expected_heads)):
            missing_heads = required_heads - set(self.expected_heads)
            raise PolicyValidationError(f"expected_heads missing required heads: {missing_heads}")
        if self.train_examples < 0 or self.val_examples < 0 or self.test_examples < 0:
            raise PolicyValidationError("Example counts must be >= 0.")
        for precision, meta in self.onnx_artifacts.items():
            if not isinstance(meta, dict):
                raise PolicyValidationError(f"onnx_artifacts[{precision!r}] must be an object.")
            fname = str(meta.get("filename", ""))
            if not fname or "/" in fname or "\\" in fname or ".." in fname:
                raise PolicyValidationError(
                    f"Unsafe ONNX filename for {precision!r}: {fname!r}"
                )
            sha = str(meta.get("sha256", ""))
            if len(sha) < 32:
                raise PolicyValidationError(
                    f"Invalid SHA-256 for onnx_artifacts[{precision!r}]."
                )


def load_routing_policy(path: Path) -> RoutingPolicy:
    """Load and strictly validate a RoutingPolicy JSON file."""
    if not path.is_file():
        raise PolicyValidationError(f"Routing policy file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyValidationError(f"Invalid JSON in routing policy {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyValidationError("Routing policy JSON root must be an object.")

    try:
        raw_thresholds = raw["team_confidence_thresholds"]
        if not isinstance(raw_thresholds, dict):
            raise PolicyValidationError("team_confidence_thresholds must be an object.")
        team_thresholds: dict[Team, float] = {}
        for key, value in raw_thresholds.items():
            try:
                team_enum = Team(key)
            except ValueError as exc:
                raise PolicyValidationError(
                    f"Unknown team in team_confidence_thresholds: {key!r}"
                ) from exc
            team_thresholds[team_enum] = _require_unit_float(
                f"team_confidence_thresholds.{key}", value
            )

        raw_flags = raw["flag_thresholds"]
        raw_prio = raw["priority_thresholds"]
        policy = RoutingPolicy(
            policy_version=str(raw["policy_version"]),
            taxonomy_version=str(raw["taxonomy_version"]),
            team_confidence_thresholds=team_thresholds,
            min_top_margin=_require_unit_float("min_top_margin", raw["min_top_margin"]),
            min_language_confidence=_require_unit_float(
                "min_language_confidence", raw.get("min_language_confidence", 0.5)
            ),
            flag_thresholds=FlagThresholds(
                churn_risk=_require_unit_float(
                    "flag_thresholds.churn_risk", raw_flags["churn_risk"]
                ),
                legal_escalation=_require_unit_float(
                    "flag_thresholds.legal_escalation", raw_flags["legal_escalation"]
                ),
                hostility_abuse=_require_unit_float(
                    "flag_thresholds.hostility_abuse", raw_flags["hostility_abuse"]
                ),
            ),
            priority_thresholds=PriorityThresholds(
                p3_min=_require_unit_float("priority_thresholds.p3_min", raw_prio["p3_min"]),
                p2_min=_require_unit_float("priority_thresholds.p2_min", raw_prio["p2_min"]),
                p1_min=_require_unit_float("priority_thresholds.p1_min", raw_prio["p1_min"]),
            ),
            escalate_on_p1=bool(raw.get("escalate_on_p1", True)),
            escalate_on_legal=bool(raw.get("escalate_on_legal", True)),
            escalate_on_hostility=bool(raw.get("escalate_on_hostility", True)),
            escalate_on_critical_security=bool(raw.get("escalate_on_critical_security", True)),
        )
    except (KeyError, TypeError, DomainValidationError) as exc:
        raise PolicyValidationError(f"Malformed routing policy {path}: {exc}") from exc
    return policy


def load_model_manifest(path: Path) -> ModelManifest:
    """Load and strictly validate a ModelManifest JSON file."""
    if not path.is_file():
        raise PolicyValidationError(f"Model manifest file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyValidationError(f"Invalid JSON in model manifest {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyValidationError("Model manifest JSON root must be an object.")
    try:
        raw_temps = raw.get("temperatures", {})
        if not isinstance(raw_temps, dict):
            raise PolicyValidationError("temperatures must be an object.")
        temps = {str(k): float(v) for k, v in raw_temps.items()}
        heads = tuple(str(h) for h in raw["expected_heads"])
        raw_onnx = raw.get("onnx_artifacts", {})
        if not isinstance(raw_onnx, dict):
            raise PolicyValidationError("onnx_artifacts must be an object.")
        return ModelManifest(
            model_version=str(raw["model_version"]),
            taxonomy_version=str(raw["taxonomy_version"]),
            base_model=str(raw["base_model"]),
            weights_sha256=str(raw["weights_sha256"]),
            trained_at=str(raw["trained_at"]),
            train_examples=int(raw.get("train_examples", 0)),
            val_examples=int(raw.get("val_examples", 0)),
            test_examples=int(raw.get("test_examples", 0)),
            temperatures=temps,
            expected_heads=heads,
            onnx_artifacts=raw_onnx,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PolicyValidationError(f"Malformed model manifest {path}: {exc}") from exc
