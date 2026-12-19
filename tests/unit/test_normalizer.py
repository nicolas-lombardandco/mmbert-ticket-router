"""Unit tests for Stage 1A normalization, GDPR PII masking, and ReDoS immunity."""

from __future__ import annotations

import time

from mmBert_router.core.domain import PiiType
from mmBert_router.core.normalizer import is_valid_iban, is_valid_luhn, mask_pii, preprocess_ticket


def test_multilingual_normalization_preserves_scripts() -> None:
    ar = "مرحباً\u200b،\u00a0نحتاج مساعدة\x00فورية"
    res = preprocess_ticket(ar)
    assert "مرحباً" in res.cleaned_text
    assert "\u200b" not in res.cleaned_text
    assert "\x00" not in res.cleaned_text

    fr = "Bonjour\u2019été\u00a0!\n\n\n\nMerci."
    assert preprocess_ticket(fr).cleaned_text == "Bonjour'été !\nMerci."


def test_valid_pii_detection_and_masking_no_leak() -> None:
    fake_iban = "FR76 3000 6000 0112 3456 7890 189"
    fake_card = "4532 0151 1283 0366"
    fake_email = "client.test@example.org"
    fake_phone = "06 12 34 56 78"

    assert is_valid_iban(fake_iban)
    assert is_valid_luhn(fake_card.replace(" ", ""))

    text = f"IBAN {fake_iban}, CB {fake_card}, mail {fake_email}, tel {fake_phone}."
    masked, detected = mask_pii(text)
    assert PiiType.IBAN in detected
    assert PiiType.CREDIT_CARD in detected
    assert PiiType.EMAIL in detected
    assert PiiType.PHONE in detected
    assert fake_iban not in masked
    assert fake_card not in masked
    assert fake_email not in masked
    assert fake_phone not in masked


def test_technical_references_and_invalid_checksums_not_flagged() -> None:
    text = "Réf 06-B45-2026, erreur ERR-9901 le 06/11 à 08h30, montant 1 250,00 EUR."
    masked, detected = mask_pii(text)
    assert detected == ()
    assert masked == text

    # 16 digits failing Luhn
    assert not is_valid_luhn("4532015112830367")
    masked_card, det_card = mask_pii("Numéro série 4532 0151 1283 0367")
    assert PiiType.CREDIT_CARD not in det_card
    assert "4532 0151 1283 0367" in masked_card

    # Invalid IBAN mod-97
    assert not is_valid_iban("FR76 3000 6000 0112 3456 7890 188")
    _, det_iban = mask_pii("Code FR76 3000 6000 0112 3456 7890 188")
    assert PiiType.IBAN not in det_iban


def test_redos_safety_and_truncation() -> None:
    pathological = ("a.b-c@d." * 500)[:4000]
    t0 = time.perf_counter()
    res = preprocess_ticket(pathological, max_model_tokens=256)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 20.0
    assert res.input_truncated is True
    assert len(res.full_cleaned_text) >= len(res.cleaned_text)


def test_siren_order_ids_and_invalid_nir_not_flagged() -> None:
    from mmBert_router.core.normalizer import is_valid_nir

    text = "SIREN 552100554, commande 123456789, code 06-B45-2026."
    masked, detected = mask_pii(text)
    assert detected == ()
    assert masked == text

    # Valid French & international phones ARE masked
    m_fr, d_fr = mask_pii("Appelez le 06 12 34 56 78 ou +33 6 12 34 56 78.")
    assert PiiType.PHONE in d_fr
    assert "06 12 34 56 78" not in m_fr
    assert "+33 6 12 34 56 78" not in m_fr

    # Invalid NIR mod-97 key rejected
    assert not is_valid_nir("1 85 05 78 006 084 00")
    _, d_nir = mask_pii("ID 1 85 05 78 006 084 00")
    assert PiiType.NIR not in d_nir
    # Valid NIR mod-97 key accepted (97 - (1850578006084 % 97) = 91)
    assert is_valid_nir("1 85 05 78 006 084 91")
    _, d_nir_ok = mask_pii("NIR 1 85 05 78 006 084 91")
    assert PiiType.NIR in d_nir_ok
