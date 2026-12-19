"""Canonical closed taxonomy constants shared across offline ML scripts."""

from __future__ import annotations

TEAM_OPTIONS: list[str] = [
    "facturation",
    "support_technique",
    "securite_rgpd",
    "commercial",
    "litige_juridique",
    "autre",
]

PRIORITY_OPTIONS: list[str] = ["P1", "P2", "P3", "P4"]

LANGUAGE_OPTIONS: list[str] = ["fr", "en", "es", "ar"]

PRIORITY_TO_SCORE: dict[str, float] = {
    "P1": 0.92,
    "P2": 0.68,
    "P3": 0.42,
    "P4": 0.15,
}

