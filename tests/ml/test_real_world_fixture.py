"""Anti-contamination test ensuring real_world_regression.json never overlaps dataset splits."""

from __future__ import annotations

import json
from pathlib import Path

from ml.audit_dataset import normalize_for_dedup

ROOT = Path(__file__).resolve().parents[2]


def test_real_world_fixture_disjoint_from_clean_dataset() -> None:
    fixture_path = ROOT / "tests" / "fixtures" / "real_world_regression.json"
    dataset_path = ROOT / "data" / "dataset_clean.jsonl"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(cases) >= 7
    if not dataset_path.is_file():
        return

    dataset_norms = {
        normalize_for_dedup(json.loads(line)["text"])
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    overlaps = [
        c["id"] for c in cases if normalize_for_dedup(c["text"]) in dataset_norms
    ]
    assert not overlaps, f"Real-world regression fixture contaminated dataset: {overlaps}"
