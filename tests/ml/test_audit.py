"""Unit tests for the offline dataset auditor."""

from __future__ import annotations

import json
from pathlib import Path

from ml.audit_dataset import audit_dataset_file


def _row(
    row_id: str,
    split: str,
    text: str,
    team: str = "facturation",
    priority: str = "P2",
    lang: str = "fr",
    legal: bool = False,
) -> str:
    return json.dumps(
        {
            "identifiant": row_id,
            "split": split,
            "text": text,
            "decisions": {
                "team": team,
                "priority": priority,
                "churn_risk": False,
                "legal_escalation": legal,
                "hostility_abuse": False,
                "language": lang,
            },
            "metadata": {"niveau_difficulte": "standard"},
        },
        ensure_ascii=False,
    )


def test_audit_detects_exact_and_near_leakage(tmp_path: Path) -> None:
    ds = tmp_path / "ds.jsonl"
    lines = [
        _row(
            "1",
            "entraînement",
            "Bonjour je souhaite recevoir ma facture du mois de mars rapidement.",
        ),
        _row("2", "validation", "Merci de vérifier le montant de l'abonnement annuel."),
        _row("3", "test", "bonjour je souhaite recevoir ma facture du mois de mars rapidement!"),
    ]
    ds.write_text("\n".join(lines), encoding="utf-8")
    res, _ = audit_dataset_file(ds)
    assert res.passed is False
    assert len(res.exact_leakages) == 1


def test_audit_rejects_bad_script_and_missing_fields(tmp_path: Path) -> None:
    ds = tmp_path / "bad.jsonl"
    lines = [
        "{bad json",
        _row("1", "entraînement", "Привет мир ceci est un test français", lang="fr"),
        _row("2", "test", "Hello valid", team="unknown_team", lang="en"),
    ]
    ds.write_text("\n".join(lines), encoding="utf-8")
    res, _ = audit_dataset_file(ds)
    assert res.passed is False
    assert len(res.errors) >= 3


def test_audit_blocks_legal_mismatch_and_intra_near_dup(tmp_path: Path) -> None:
    ds = tmp_path / "near.jsonl"
    lines = [
        _row(
            "1",
            "entraînement",
            "Bonjour je vous contacte pour la facture mensuelle du compte entreprise Alpha.",
            team="facturation",
            legal=True,
        ),
        _row(
            "2",
            "entraînement",
            "Bonjour je vous contacte pour la facture mensuelle du compte entreprise Bêta.",
            team="facturation",
            legal=False,
        ),
        _row("3", "validation", "Merci de vérifier le statut API de notre environnement staging.", team="support_technique"),
        _row("4", "test", "We need a quote for 50 enterprise licenses next quarter.", team="commercial", lang="en"),
    ]
    ds.write_text("\n".join(lines), encoding="utf-8")
    res, _ = audit_dataset_file(ds, near_dup_threshold=0.75, check_intra_near_dups=True)
    assert res.passed is False
    assert any("legal_escalation=True" in e for e in res.errors)
    assert len(res.intra_near_duplicates) >= 1
