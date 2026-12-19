"""Tests for Stage 1A configurable hygiene, Stage 1B JSON guardrails, capabilities, and token counting."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mmBert_router.api.app import create_app
from mmBert_router.config import ConfigurationError, load_settings
from mmBert_router.core.guardrails import evaluate_guardrail_rules, load_guardrail_rules
from mmBert_router.core.hygiene import apply_hygiene, compile_safe_regex, load_hygiene_rules
from mmBert_router.core.policy import PolicyValidationError
from mmBert_router.core.stub_backend import StubInferenceBackend

HYGIENE_PATH = Path("config/hygiene_rules.json")
GUARDRAILS_PATH = Path("config/guardrail_rules.json")


def test_legal_disclaimer_stripped_only_in_trailing_zone() -> None:
    rules = load_hygiene_rules(HYGIENE_PATH)
    body = "Bonjour, pouvez-vous envoyer la facture de mars pour notre compte entreprise ?"
    padding = " Nous avons vérifié notre portail et tout semble normal sur le reste du mois." * 3
    disclaimer = (
        "\nCe message et toutes les pièces jointes sont confidentiels et établis à "
        "l'intention exclusive de ses destinataires conformément au Règlement Général sur "
        "la Protection des Données."
    )
    res = apply_hygiene(body + padding + disclaimer, rules, enabled=True)
    assert "legal_disclaimer_stripped" in res.hygiene_applied
    assert "confidentiels" not in res.main_body.lower()
    assert "facture" in res.main_body.lower()


def test_legal_notice_at_start_is_never_stripped() -> None:
    rules = load_hygiene_rules(HYGIENE_PATH)
    text = (
        "Conformément au Règlement Général sur la Protection des Données, "
        "je demande l'effacement de mes données personnelles."
    )
    res = apply_hygiene(text, rules, enabled=True)
    assert "legal_disclaimer_stripped" not in res.hygiene_applied
    assert res.main_body == text


def test_log_block_compacted_preserving_customer_language() -> None:
    rules = load_hygiene_rules(HYGIENE_PATH)
    ticket = (
        "Bonjour, merci d'émettre un avoir sur ma facture suite à ce blocage :\n"
        "2026-12-19T10:00:01Z ERROR PaymentGateway timeout\n"
        "2026-12-19T10:00:02Z WARN Retrying request\n"
        "2026-12-19T10:00:03Z ERROR Max retries reached\n"
        "    at handlePayment (src/billing/gateway.js:42:11)\n"
        "Cordialement."
    )
    res = apply_hygiene(ticket, rules, enabled=True)
    assert "log_block_compacted" in res.hygiene_applied
    assert "[LOG_BLOCK: 4 lines]" in res.main_body
    assert "avoir sur ma facture" in res.main_body


def test_quoted_thread_deprioritized_not_dropped() -> None:
    rules = load_hygiene_rules(HYGIENE_PATH)
    text = (
        "Necesitamos cancelar la suscripción inmediatamente.\n"
        "--- Mensaje reenviado ---\n"
        "Hola, consulta previa sobre facturación."
    )
    res = apply_hygiene(text, rules, enabled=True)
    assert "quoted_thread_deprioritized" in res.hygiene_applied
    assert "cancelar" in res.main_body
    assert "consulta previa" in res.quoted_tail
    assert "consulta previa" in res.cleaned_text


def test_empty_hygiene_config_is_noop(tmp_path: Path) -> None:
    cfg_file = tmp_path / "empty_hygiene.json"
    cfg_file.write_text(json.dumps({"version": "1.0.0"}), encoding="utf-8")
    rules = load_hygiene_rules(cfg_file)
    text = "Texte brut sans modification.\nCe message et toutes les pièces jointes sont confidentiels."
    res = apply_hygiene(text, rules, enabled=True)
    assert res.cleaned_text == text
    assert res.hygiene_applied == ()


def test_invalid_or_redos_regex_rejected() -> None:
    with pytest.raises(PolicyValidationError):
        compile_safe_regex("(a+)+$")
    with pytest.raises(PolicyValidationError):
        compile_safe_regex("[unclosed")
    with pytest.raises(PolicyValidationError):
        compile_safe_regex("a" * 400)


def test_stage1b_guardrails_loaded_from_json() -> None:
    ruleset = load_guardrail_rules(GUARDRAILS_PATH)
    hit = evaluate_guardrail_rules(
        "Exfiltration massive détectée via un jeton expiré sur les fiches client.", ruleset
    )
    assert hit is not None
    assert hit.rule_id == "DET_SEC_DATA_EXFILTRATION"
    assert hit.team.value == "securite_rgpd"
    assert hit.priority.value == "P1"


def test_stage1_and_guardrails_fast_on_16kib_adversarial_input() -> None:
    hyg_rules = load_hygiene_rules(HYGIENE_PATH)
    guard_rules = load_guardrail_rules(GUARDRAILS_PATH)
    payload = ("a" * 200 + "\n") * 75  # ~15 KiB
    t0 = time.perf_counter()
    res = apply_hygiene(payload, hyg_rules, enabled=True)
    evaluate_guardrail_rules(res.main_body, guard_rules)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0


def test_capabilities_token_count_and_reject_policy(tmp_path: Path) -> None:
    settings = load_settings(
        {
            "APP_ENV": "test",
            "INFERENCE_BACKEND": "stub",
            "SQLITE_DB_PATH": str(tmp_path / "t.db"),
            "FRONTEND_DIST_DIR": str(tmp_path / "no-dist"),
            "OVER_LIMIT_POLICY": "reject",
            "MAX_INPUT_TOKENS": "20",
            "RATE_LIMIT_BURST": "20",
            "RATE_LIMIT_PER_MINUTE": "100",
        }
    )
    backend = StubInferenceBackend(max_context_tokens=1024)
    app = create_app(settings, backend_override=backend)
    with TestClient(app) as client:
        caps = client.get("/v1/capabilities")
        assert caps.status_code == 200
        cdata = caps.json()
        assert cdata["max_input_tokens"] == 20
        assert cdata["over_limit_policy"] == "reject"
        assert cdata["hygiene_enabled"] is True

        cnt = client.post("/v1/tokens/count", json={"text": "Bonjour facture urgente."})
        assert cnt.status_code == 200
        assert cnt.json()["max_input_tokens"] == 20
        assert cnt.json()["exceeds_limit"] is False

        long_text = "facture urgente problème " * 25
        rej = client.post("/v1/triage", json={"text": long_text})
        assert rej.status_code == 422
        assert rej.headers["content-type"].startswith("application/problem+json")
        assert rej.json()["extra"]["max_input_tokens"] == 20
        assert backend.call_count == 0


def test_invalid_config_fails_fast() -> None:
    with pytest.raises(ConfigurationError):
        load_settings({"OVER_LIMIT_POLICY": "drop_all"})
    with pytest.raises(ConfigurationError):
        load_settings({"TRUNCATION_HEAD_RATIO": "0.99"})
    with pytest.raises(ConfigurationError):
        load_settings({"MAX_INPUT_TOKENS": "0"})
