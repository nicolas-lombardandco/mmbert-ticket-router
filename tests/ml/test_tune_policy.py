"""Unit tests for validation-only routing policy threshold optimizer."""

from __future__ import annotations

import numpy as np
import pytest
from ml.tune_policy import tune_policy_from_validation


def test_tune_policy_refuses_test_split() -> None:
    dummy = np.zeros((4, 6))
    with pytest.raises(ValueError, match="forbidden"):
        tune_policy_from_validation(
            val_team_probs=dummy,
            val_team_true=np.zeros(4, dtype=int),
            val_flag_probs=np.zeros((4, 3)),
            val_flag_true=np.zeros((4, 3), dtype=int),
            split_name="test",
        )


def test_tune_policy_improves_thresholds_on_synthetic_val() -> None:
    rng = np.random.default_rng(42)
    n = 100
    team_true = rng.integers(0, 6, size=n)
    team_probs = np.full((n, 6), 0.04)
    for i in range(n):
        team_probs[i, team_true[i]] = 0.80

    flag_true = np.zeros((n, 3), dtype=int)
    flag_true[:20, 0] = 1
    flag_true[:15, 1] = 1
    flag_true[:10, 2] = 1
    flag_probs = np.clip(flag_true * 0.65 + rng.uniform(0.0, 0.25, size=(n, 3)), 0.0, 1.0)

    policy, report = tune_policy_from_validation(
        val_team_probs=team_probs,
        val_team_true=team_true,
        val_flag_probs=flag_probs,
        val_flag_true=flag_true,
        split_name="val",
    )
    assert policy["policy_version"] == "1.1.0"
    assert report["churn_risk"]["val_f1"] >= 0.85
    assert report["legal_escalation"]["val_f2"] >= 0.85
