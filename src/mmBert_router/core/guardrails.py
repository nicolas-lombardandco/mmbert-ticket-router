"""Stage 1B configurable guardrail loader (pure stdlib, anti-ReDoS validated)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmBert_router.core.domain import DeterministicRuleHit, Priority, Team
from mmBert_router.core.hygiene import compile_safe_regex
from mmBert_router.core.policy import PolicyValidationError


@dataclass(frozen=True, slots=True)
class GuardrailRule:
    rule_id: str
    team: Team
    priority: Priority
    short_circuit: bool
    respect_negative_context: bool
    legal_escalation: bool
    hostility_abuse: bool
    churn_risk: bool
    reason: str
    patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True, slots=True)
class GuardrailRuleSet:
    version: str
    negative_context_patterns: tuple[re.Pattern[str], ...]
    rules: tuple[GuardrailRule, ...]


_ALLOWED_TOP_KEYS = {"version", "negative_context_patterns", "rules"}


def load_guardrail_rules(path: Path) -> GuardrailRuleSet:
    """Load and strictly validate config/guardrail_rules.json."""
    if not path.is_file():
        raise PolicyValidationError(f"Guardrail rules file not found: {path}")
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyValidationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyValidationError(f"Guardrail rules root must be a JSON object in {path}.")
    unknown = set(raw.keys()) - _ALLOWED_TOP_KEYS
    if unknown:
        raise PolicyValidationError(
            f"Unknown top-level keys in guardrail rules: {sorted(unknown)}"
        )

    neg_pats = tuple(
        compile_safe_regex(p, flags=re.IGNORECASE)
        for p in raw.get("negative_context_patterns", [])
    )
    rules: list[GuardrailRule] = []
    for item in raw.get("rules", []):
        if not isinstance(item, dict):
            raise PolicyValidationError("Each guardrail rule must be an object.")
        try:
            team = Team(str(item["team"]))
            priority = Priority(str(item["priority"]))
        except (KeyError, ValueError) as exc:
            raise PolicyValidationError(f"Invalid team/priority in guardrail rule: {exc}") from exc
        pats = tuple(
            compile_safe_regex(p, flags=re.IGNORECASE) for p in item.get("patterns", [])
        )
        if not pats:
            raise PolicyValidationError(
                f"Guardrail rule {item.get('rule_id')!r} must have at least one pattern."
            )
        rules.append(
            GuardrailRule(
                rule_id=str(item["rule_id"]),
                team=team,
                priority=priority,
                short_circuit=bool(item.get("short_circuit", True)),
                respect_negative_context=bool(item.get("respect_negative_context", True)),
                legal_escalation=bool(item.get("legal_escalation", False)),
                hostility_abuse=bool(item.get("hostility_abuse", False)),
                churn_risk=bool(item.get("churn_risk", False)),
                reason=str(item.get("reason", "")),
                patterns=pats,
            )
        )
    return GuardrailRuleSet(
        version=str(raw.get("version", "1.0.0")),
        negative_context_patterns=neg_pats,
        rules=tuple(rules),
    )


def evaluate_guardrail_rules(
    text: str,
    ruleset: GuardrailRuleSet,
) -> DeterministicRuleHit | None:
    """Evaluate configured Stage 1B guardrails against cleaned main ticket body."""
    if not text or not ruleset.rules:
        return None
    has_negative = any(p.search(text) for p in ruleset.negative_context_patterns)
    for rule in ruleset.rules:
        if rule.respect_negative_context and has_negative:
            continue
        if any(p.search(text) for p in rule.patterns):
            return DeterministicRuleHit(
                rule_id=rule.rule_id,
                team=rule.team,
                priority=rule.priority,
                short_circuit=rule.short_circuit,
                legal_escalation=rule.legal_escalation,
                hostility_abuse=rule.hostility_abuse,
                churn_risk=rule.churn_risk,
                reason=rule.reason,
            )
    return None
