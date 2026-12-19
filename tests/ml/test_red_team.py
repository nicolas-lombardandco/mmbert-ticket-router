"""Unit tests for Ollama adversarial red-team JSON extraction and validation."""

from __future__ import annotations

from ml.audit_dataset import normalize_for_dedup
from ml.red_team import extract_json_payload, validate_candidate


def test_extract_json_strips_think_tags() -> None:
    raw = (
        "<think>Let me craft a tricky French ticket...</think>\n"
        '```json\n{"text": "Bonjour, pouvez-vous tuer le processus bloqué en recette ?", '
        '"decisions": {"team": "support_technique", "priority": "P3", '
        '"churn_risk": false, "legal_escalation": false, "hostility_abuse": false, "language": "fr"}}\n```'
    )
    parsed = extract_json_payload(raw)
    assert parsed is not None
    assert parsed["decisions"]["team"] == "support_technique"


def test_validate_candidate_blocks_test_contamination_and_bad_scripts() -> None:
    test_text = "Ceci est un ticket gelé dans le lot de test."
    test_norms = {normalize_for_dedup(test_text)}

    contaminated = {
        "text": test_text,
        "decisions": {
            "team": "facturation",
            "priority": "P2",
            "churn_risk": False,
            "legal_escalation": False,
            "hostility_abuse": False,
            "language": "fr",
        },
    }
    assert validate_candidate(contaminated, test_norms) is False

    cyrillic = {
        "text": "Привет ceci est un ticket français invalide.",
        "decisions": contaminated["decisions"],
    }
    assert validate_candidate(cyrillic, test_norms) is False

    valid = {
        "text": "Merci de vérifier le montant de notre facture mensuelle svp.",
        "decisions": contaminated["decisions"],
    }
    assert validate_candidate(valid, test_norms) is True
