"""Unit tests for immutable domain models, RoutingPolicy, and ModelManifest."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from mmBert_router.core.domain import (
    ALL_TEAMS,
    DomainValidationError,
    Language,
    ModelPrediction,
    Team,
)
from mmBert_router.core.policy import (
    PolicyValidationError,
    load_model_manifest,
    load_routing_policy,
)

ROOT = Path(__file__).resolve().parents[2]


def _valid_team_probs() -> dict[Team, float]:
    return {
        Team.FACTURATION: 0.70,
        Team.SUPPORT_TECHNIQUE: 0.10,
        Team.SECURITE_RGPD: 0.05,
        Team.COMMERCIAL: 0.05,
        Team.LITIGE_JURIDIQUE: 0.05,
        Team.AUTRE: 0.05,
    }


def test_model_prediction_valid_and_immutable() -> None:
    pred = ModelPrediction(
        team_probs=_valid_team_probs(),
        priority_score=0.5,
        churn_risk_prob=0.1,
        legal_escalation_prob=0.05,
        hostility_abuse_prob=0.02,
        language_probs={Language.FR: 0.95, Language.EN: 0.05},
    )
    with pytest.raises(FrozenInstanceError):
        pred.priority_score = 0.9  # type: ignore[misc]


@pytest.mark.parametrize("bad_prob", [-0.01, 1.01, math.nan, math.inf])
def test_model_prediction_rejects_invalid_probabilities(bad_prob: float) -> None:
    with pytest.raises(DomainValidationError):
        ModelPrediction(
            team_probs=_valid_team_probs(),
            priority_score=bad_prob,
            churn_risk_prob=0.1,
            legal_escalation_prob=0.05,
            hostility_abuse_prob=0.02,
            language_probs={Language.FR: 1.0},
        )


def test_model_prediction_rejects_incomplete_or_bad_sum_teams() -> None:
    incomplete = {t: 0.2 for t in ALL_TEAMS[:-1]}
    with pytest.raises(DomainValidationError, match="all 6 teams"):
        ModelPrediction(
            team_probs=incomplete,
            priority_score=0.5,
            churn_risk_prob=0.1,
            legal_escalation_prob=0.0,
            hostility_abuse_prob=0.0,
            language_probs={Language.FR: 1.0},
        )

    bad_sum = {t: 0.5 for t in ALL_TEAMS}
    with pytest.raises(DomainValidationError, match=r"sum to ~1\.0"):
        ModelPrediction(
            team_probs=bad_sum,
            priority_score=0.5,
            churn_risk_prob=0.1,
            legal_escalation_prob=0.0,
            hostility_abuse_prob=0.0,
            language_probs={Language.FR: 1.0},
        )


def test_load_default_routing_policy() -> None:
    policy = load_routing_policy(ROOT / "config" / "routing_policy.json")
    assert policy.policy_version.count(".") == 2
    assert set(policy.team_confidence_thresholds.keys()) == set(ALL_TEAMS)


def test_load_routing_policy_bad_paths(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="Invalid JSON"):
        load_routing_policy(bad_json)

    missing_team = json.loads((ROOT / "config" / "routing_policy.json").read_text(encoding="utf-8"))
    del missing_team["team_confidence_thresholds"]["autre"]
    p1 = tmp_path / "missing_team.json"
    p1.write_text(json.dumps(missing_team), encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="all 6 teams"):
        load_routing_policy(p1)

    bad_prio = json.loads((ROOT / "config" / "routing_policy.json").read_text(encoding="utf-8"))
    bad_prio["priority_thresholds"] = {"p3_min": 0.6, "p2_min": 0.5, "p1_min": 0.8}
    p2 = tmp_path / "bad_prio.json"
    p2.write_text(json.dumps(bad_prio), encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="priority_thresholds"):
        load_routing_policy(p2)


def test_model_manifest_validation(tmp_path: Path) -> None:
    valid = {
        "model_version": "mmBert-ticket-router-v1.0.0",
        "taxonomy_version": "1.0.0",
        "base_model": "convaiinnovations/mmBert",
        "weights_sha256": "a" * 64,
        "trained_at": "2026-12-19T12:00:00Z",
        "train_examples": 2754,
        "val_examples": 459,
        "test_examples": 456,
        "temperatures": {"team": 1.0},
        "expected_heads": [
            "team",
            "priority",
            "churn_risk",
            "legal_escalation",
            "hostility_abuse",
            "language",
        ],
    }
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(valid), encoding="utf-8")
    loaded = load_model_manifest(manifest_file)
    assert loaded.model_version == "mmBert-ticket-router-v1.0.0"

    valid["taxonomy_version"] = "2.0.0"
    manifest_file.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="taxonomy_version"):
        load_model_manifest(manifest_file)
