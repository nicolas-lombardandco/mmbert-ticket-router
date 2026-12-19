"""Deduplicate dataset.json cleanly while preserving template-disjoint splits (0 leakage)."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.audit_dataset import SPLIT_MAP, normalize_for_dedup


def prepare_clean_dataset(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Remove all intra-split and inter-split duplicates while keeping template-disjoint splits."""
    clean_rows: list[dict[str, Any]] = []
    seen_global: set[str] = set()
    removed_dups: Counter[str] = Counter()
    kept_counts: Counter[str] = Counter()

    for lineno, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            snippet = line[max(0, exc.colno - 40) : exc.colno + 40]
            raise ValueError(
                f"Invalid JSON at {input_path}:{lineno} col {exc.colno}: {exc.msg} | ...{snippet}..."
            ) from exc
        # Normalize flat rows (e.g., long_batch_*) into the standard nested schema
        if "decisions" not in row and "team" in row:
            row = {
                "identifiant": row.get("identifiant") or f"TKT-AUTO-{lineno:05d}",
                "split": row["split"],
                "text": row["text"],
                "decisions": {
                    "team": row["team"],
                    "priority": row["priority"],
                    "churn_risk": bool(row.get("churn_risk", False)),
                    "legal_escalation": bool(row.get("legal_escalation", False)),
                    "hostility_abuse": bool(row.get("hostility_abuse", False)),
                    "language": row["language"],
                },
                "metadata": row.get("metadata")
                or {
                    "niveau_difficulte": "long_context",
                    "template_family": row.get("template_family", "auto"),
                    "tranche_longueur": "long",
                },
            }
        sp = SPLIT_MAP[row["split"]]
        norm = normalize_for_dedup(row["text"])
        if norm in seen_global:
            removed_dups[sp] += 1
            continue
        seen_global.add(norm)
        clean_rows.append(row)
        kept_counts[sp] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in clean_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    test_rows = [r for r in clean_rows if SPLIT_MAP[r["split"]] == "test"]
    h = hashlib.sha256()
    for r in sorted(test_rows, key=lambda x: str(x.get("identifiant", ""))):
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")

    return {
        "input_rows": len(clean_rows) + sum(removed_dups.values()),
        "duplicates_removed": dict(removed_dups),
        "unique_total": len(clean_rows),
        "split_counts": dict(kept_counts),
        "test_sha256": h.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and deduplicate dataset.json.")
    parser.add_argument("--input", type=Path, default=Path("dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("data/dataset_clean.jsonl"))
    args = parser.parse_args()
    stats = prepare_clean_dataset(args.input, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
