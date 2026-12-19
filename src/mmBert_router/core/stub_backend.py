"""Deterministic zero-dependency stub inference backend for dev, CI, and tests."""

from __future__ import annotations

import asyncio
import re

from mmBert_router.core.backend import BackendStatus, InferenceError, InferenceResult
from mmBert_router.core.domain import ALL_TEAMS, Language, ModelPrediction, Team

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _normalize_dist(scores: dict[Team, float]) -> dict[Team, float]:
    total = sum(scores.values())
    if total <= 0:
        return {t: round(1.0 / len(ALL_TEAMS), 6) for t in ALL_TEAMS}
    raw = {t: scores[t] / total for t in ALL_TEAMS}
    rounded = {t: round(v, 6) for t, v in raw.items()}
    diff = round(1.0 - sum(rounded.values()), 6)
    first_team = max(rounded, key=lambda t: rounded[t])
    rounded[first_team] = round(rounded[first_team] + diff, 6)
    return rounded


def _detect_lang(text: str) -> dict[Language, float]:
    if _ARABIC_RE.search(text):
        return {Language.AR: 0.96, Language.FR: 0.02, Language.EN: 0.01, Language.ES: 0.01}
    lowered = text.lower()
    if any(
        k in lowered
        for k in ("hello", "invoice", "please", "outage", "cancel", "refund", "account", "our ")
    ):
        return {Language.EN: 0.93, Language.FR: 0.03, Language.ES: 0.02, Language.AR: 0.02}
    if any(
        k in lowered
        for k in ("hola", "factura", "gracias", "urgente", "problema", "nuestro", "reembolso")
    ):
        return {Language.ES: 0.93, Language.FR: 0.03, Language.EN: 0.02, Language.AR: 0.02}
    return {Language.FR: 0.94, Language.EN: 0.02, Language.ES: 0.02, Language.AR: 0.02}


class StubInferenceBackend:
    """Fast deterministic backend with configurable fault/latency hooks for testing."""

    def __init__(
        self,
        *,
        model_version: str = "stub-mmBert-v1.0.0",
        simulated_latency_s: float = 0.0,
        fail_with: Exception | None = None,
        ready: bool = True,
        forced_prediction: ModelPrediction | None = None,
        max_context_tokens: int = 1024,
    ) -> None:
        self._model_version = model_version
        self._simulated_latency_s = simulated_latency_s
        self._fail_with = fail_with
        self._ready = ready
        self._forced_prediction = forced_prediction
        self._max_context_tokens = max_context_tokens
        self.call_count = 0

    @property
    def model_version(self) -> str:
        return self._model_version

    def status(self) -> BackendStatus:
        return BackendStatus(
            ready=self._ready,
            model_version=self._model_version,
            backend_name="stub",
            public_fallback_active=False,
            queue_depth=0,
            max_queue_depth=4,
            circuit_state="CLOSED",
            max_context_tokens=self._max_context_tokens,
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        words = len(text.split())
        return max(words, int(len(text) / 3.8))

    def set_failure(self, exc: Exception | None) -> None:
        self._fail_with = exc

    def set_prediction(self, pred: ModelPrediction | None) -> None:
        self._forced_prediction = pred

    async def predict(self, text: str) -> InferenceResult:
        self.call_count += 1
        if self._simulated_latency_s > 0:
            await asyncio.sleep(self._simulated_latency_s)
        if self._fail_with is not None:
            raise self._fail_with
        if not self._ready:
            raise InferenceError("Stub backend marked not ready.")
        if self._forced_prediction is not None:
            return InferenceResult(
                prediction=self._forced_prediction,
                queue_wait_ms=0.0,
                inference_ms=round(self._simulated_latency_s * 1000.0, 3),
            )

        lowered = text.lower()
        scores = {t: 0.03 for t in ALL_TEAMS}
        priority_score = 0.38
        churn_prob = 0.08
        legal_prob = 0.04
        hostility_prob = 0.04

        # Ambiguous ultra-short message -> intentional gray zone (HUMAN_TRIAGE)
        if len(text.split()) <= 8 and any(
            p in lowered
            for p in (
                "ne passe plus",
                "doesn't work",
                "no funciona",
                "ça marche pas",
                "bonjour, problème",
            )
        ):
            scores[Team.SUPPORT_TECHNIQUE] = 0.44
            scores[Team.FACTURATION] = 0.40
            scores[Team.AUTRE] = 0.08
            priority_score = 0.45
        elif any(
            k in lowered
            for k in (
                "avocat",
                "tribunal",
                "lawyer",
                "lawsuit",
                "juridique",
                "litige",
                "abogado",
                "محامي",
            )
        ):
            scores[Team.LITIGE_JURIDIQUE] = 0.88
            legal_prob = 0.91
            priority_score = 0.82
        elif any(
            k in lowered
            for k in (
                "rgpd",
                "gdpr",
                "fuite",
                "pirat",
                "breach",
                "données personnelles",
                "accès non autorisé",
                "تسريب",
            )
        ):
            scores[Team.SECURITE_RGPD] = 0.89
            priority_score = (
                0.86
                if any(w in lowered for w in ("fuite", "pirat", "breach", "compromis"))
                else 0.65
            )
        elif any(
            k in lowered
            for k in (
                "facture",
                "prélèvement",
                "remboursement",
                "sepa",
                "invoice",
                "refund",
                "billing",
                "factura",
                "فاتورة",
            )
        ):
            scores[Team.FACTURATION] = 0.90
            priority_score = (
                0.88
                if any(
                    w in lowered
                    for w in ("bloqu", "double", "duplic", "arrêt", "impossible de payer")
                )
                else 0.50
            )
        elif any(
            k in lowered
            for k in (
                "devis",
                "tarif",
                "offre",
                "licences",
                "démo",
                "demo",
                "quote",
                "pricing",
                "presupuesto",
                "عرض سعر",
            )
        ):
            scores[Team.COMMERCIAL] = 0.91
            priority_score = 0.25
        elif any(
            k in lowered
            for k in (
                "panne",
                "erreur",
                "api",
                "bug",
                "timeout",
                "500",
                "502",
                "outage",
                "down",
                "processus",
                "crash",
                "عطل",
            )
        ):
            scores[Team.SUPPORT_TECHNIQUE] = 0.90
            if "processus" in lowered or "staging" in lowered or "recette" in lowered:
                priority_score = 0.35
                hostility_prob = 0.03
            elif any(
                w in lowered
                for w in ("bloqu", "production", "outage", "down", "critique", "indisponible")
            ):
                priority_score = 0.90
            else:
                priority_score = 0.52
        else:
            scores[Team.AUTRE] = 0.72
            scores[Team.COMMERCIAL] = 0.14
            priority_score = 0.22

        # Soft nuance checks
        if any(
            k in lowered
            for k in (
                "concurrence",
                "résili",
                "quitter",
                "autre prestataire",
                "cancel our contract",
                "competitor",
            )
        ):
            churn_prob = 0.84
        if any(
            k in lowered
            for k in ("incompétent", "scandaleux", "ordure", "connerie", "idiot", "insulte")
        ):
            hostility_prob = 0.88

        # Polite non-hostile harsh critique stays non-hostile
        if "déçu" in lowered and "factuel" in lowered:
            hostility_prob = 0.12

        # Cosmetic fake urgency stays P4
        if "urgent" in lowered and any(
            k in lowered for k in ("couleur", "logo", "police", "bouton", "cosmétique")
        ):
            priority_score = 0.18

        pred = ModelPrediction(
            team_probs=_normalize_dist(scores),
            priority_score=priority_score,
            churn_risk_prob=churn_prob,
            legal_escalation_prob=legal_prob,
            hostility_abuse_prob=hostility_prob,
            language_probs=_detect_lang(text),
        )
        return InferenceResult(
            prediction=pred,
            queue_wait_ms=0.0,
            inference_ms=round(self._simulated_latency_s * 1000.0 + 0.15, 3),
        )
