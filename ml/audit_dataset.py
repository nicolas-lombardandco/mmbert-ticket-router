"""Dataset auditor: schema validation, taxonomy checks, anti-leakage, and integrity hashing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_TEAMS = {
    "facturation",
    "support_technique",
    "securite_rgpd",
    "commercial",
    "litige_juridique",
    "autre",
}
VALID_PRIORITIES = {"P1", "P2", "P3", "P4"}
VALID_LANGUAGES = {"fr", "en", "es", "ar"}
SPLIT_MAP = {
    "entraînement": "train",
    "entrainement": "train",
    "train": "train",
    "validation": "val",
    "val": "val",
    "test": "test",
}

# Unexpected scripts in FR/EN/ES tickets (Cyrillic, CJK, Hangul)
_UNEXPECTED_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_PUNCT_WS_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    lowered = text.lower()
    stripped = _PUNCT_WS_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", stripped).strip()


def char_ngrams(text: str, n: int = 5) -> set[str]:
    norm = normalize_for_dedup(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def compute_split_sha256(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: str(r.get("identifiant", ""))):
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class AuditResult:
    total_rows: int = 0
    valid_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    exact_leakages: list[dict[str, str]] = field(default_factory=list)
    near_leakages: list[dict[str, Any]] = field(default_factory=list)
    intra_near_duplicates: list[dict[str, Any]] = field(default_factory=list)
    opening_diversity_ratio: float = 1.0
    split_counts: dict[str, int] = field(default_factory=dict)
    team_counts: dict[str, int] = field(default_factory=dict)
    priority_counts: dict[str, int] = field(default_factory=dict)
    language_counts: dict[str, int] = field(default_factory=dict)
    difficulty_counts: dict[str, int] = field(default_factory=dict)
    flag_true_counts: dict[str, int] = field(default_factory=dict)
    test_hard_ratio: float = 0.0
    test_sha256: str = ""

    @property
    def passed(self) -> bool:
        return (
            not self.errors
            and not self.exact_leakages
            and not self.near_leakages
            and not self.intra_near_duplicates
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "error_count": len(self.errors),
            "errors": self.errors[:50],
            "warning_count": len(self.warnings),
            "warnings": self.warnings[:50],
            "exact_leakage_count": len(self.exact_leakages),
            "exact_leakages": self.exact_leakages[:20],
            "near_leakage_count": len(self.near_leakages),
            "near_leakages": self.near_leakages[:20],
            "intra_near_duplicate_count": len(self.intra_near_duplicates),
            "intra_near_duplicates": self.intra_near_duplicates[:20],
            "opening_diversity_ratio": round(self.opening_diversity_ratio, 4),
            "split_counts": self.split_counts,
            "team_counts": self.team_counts,
            "priority_counts": self.priority_counts,
            "language_counts": self.language_counts,
            "difficulty_counts": self.difficulty_counts,
            "flag_true_counts": self.flag_true_counts,
            "test_hard_ratio": round(self.test_hard_ratio, 4),
            "test_sha256": self.test_sha256,
        }


def audit_dataset_file(
    path: Path,
    *,
    near_dup_threshold: float = 0.75,
    check_near_dups: bool = True,
    check_intra_near_dups: bool = False,
    min_opening_diversity: float = 0.35,
) -> tuple[AuditResult, dict[str, list[dict[str, Any]]]]:
    """Validate dataset JSONL file, check inter-split leakage, and compute integrity hash."""
    result = AuditResult()
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_norm: dict[str, tuple[str, str]] = {}  # norm_text -> (split, id)

    teams: Counter[str] = Counter()
    priorities: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    flags_true: Counter[str] = Counter()
    test_hard = 0

    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        result.total_rows += 1
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            result.errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(row, dict):
            result.errors.append(f"Line {line_no}: root must be an object")
            continue

        row_id = str(row.get("identifiant") or f"line-{line_no}")
        raw_split = str(row.get("split", "")).strip().lower()
        split = SPLIT_MAP.get(raw_split)
        if split is None:
            result.errors.append(f"Line {line_no} ({row_id}): unknown split {raw_split!r}")
            continue

        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            result.errors.append(f"Line {line_no} ({row_id}): empty or non-string text")
            continue

        decisions = row.get("decisions")
        if not isinstance(decisions, dict):
            result.errors.append(f"Line {line_no} ({row_id}): missing decisions object")
            continue

        team = decisions.get("team")
        priority = decisions.get("priority")
        lang = decisions.get("language")
        if team not in VALID_TEAMS:
            result.errors.append(f"Line {line_no} ({row_id}): invalid team {team!r}")
            continue
        if priority not in VALID_PRIORITIES:
            result.errors.append(f"Line {line_no} ({row_id}): invalid priority {priority!r}")
            continue
        if lang not in VALID_LANGUAGES:
            result.errors.append(f"Line {line_no} ({row_id}): invalid language {lang!r}")
            continue

        flag_ok = True
        for flag_name in ("churn_risk", "legal_escalation", "hostility_abuse"):
            val = decisions.get(flag_name)
            if not isinstance(val, bool):
                result.errors.append(f"Line {line_no} ({row_id}): {flag_name} must be bool")
                flag_ok = False
        if not flag_ok:
            continue

        # Check unexpected scripts (CJK / Cyrillic / Hangul)
        if lang in {"fr", "en", "es"} and _UNEXPECTED_SCRIPT_RE.search(text):
            result.errors.append(f"Line {line_no} ({row_id}): unexpected non-Latin script in {lang}")
            continue

        # Blocking arbitration consistency check
        if decisions["legal_escalation"] and team != "litige_juridique":
            result.errors.append(
                f"Line {line_no} ({row_id}): legal_escalation=True requires team=litige_juridique, got {team}"
            )

        # Exact leakage check across splits
        norm = normalize_for_dedup(text)
        if norm in seen_norm:
            prev_split, prev_id = seen_norm[norm]
            if prev_split != split:
                result.exact_leakages.append(
                    {"id_a": prev_id, "split_a": prev_split, "id_b": row_id, "split_b": split}
                )
            else:
                result.errors.append(
                    f"Intra-split duplicate in {split}: {prev_id} == {row_id}"
                )
        else:
            seen_norm[norm] = (split, row_id)

        meta = row.get("metadata") or {}
        difficulty = str(meta.get("niveau_difficulte", "unknown"))
        if split == "test" and difficulty != "standard":
            test_hard += 1

        by_split[split].append(row)
        result.valid_rows += 1
        teams[team] += 1
        priorities[priority] += 1
        languages[lang] += 1
        difficulties[difficulty] += 1
        for flag_name in ("churn_risk", "legal_escalation", "hostility_abuse"):
            if decisions[flag_name]:
                flags_true[flag_name] += 1

    # Verify all splits non-empty and contain every team & language in test
    for split_name, split_rows in by_split.items():
        if not split_rows:
            result.errors.append(f"Split {split_name!r} is empty")
    if by_split["test"]:
        test_teams = {r["decisions"]["team"] for r in by_split["test"]}
        test_langs = {r["decisions"]["language"] for r in by_split["test"]}
        missing_teams = VALID_TEAMS - test_teams
        missing_langs = VALID_LANGUAGES - test_langs
        if missing_teams:
            result.errors.append(f"Test split missing teams: {sorted(missing_teams)}")
        if missing_langs:
            result.errors.append(f"Test split missing languages: {sorted(missing_langs)}")
        result.test_hard_ratio = test_hard / len(by_split["test"])
        result.test_sha256 = compute_split_sha256(by_split["test"])

    # Fast inverted-index near-duplicate check between train and test
    if check_near_dups and by_split["train"] and by_split["test"]:
        train_grams: list[tuple[str, set[str]]] = []
        inv_index: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(by_split["train"]):
            grams = char_ngrams(row["text"], n=5)
            train_grams.append((str(row.get("identifiant", idx)), grams))
            # Sample every 4th sorted gram for speed while maintaining high recall
            for g in sorted(grams)[::4]:
                inv_index[g].append(idx)

        for row in by_split["test"]:
            test_id = str(row.get("identifiant", "test"))
            t_grams = char_ngrams(row["text"], n=5)
            cand_hits: Counter[int] = Counter()
            for g in sorted(t_grams)[::4]:
                for idx in inv_index.get(g, ()):
                    cand_hits[idx] += 1
            for idx, hits in cand_hits.most_common(5):
                if hits < 3:
                    break
                train_id, tr_grams = train_grams[idx]
                sim = jaccard_similarity(t_grams, tr_grams)
                if sim >= near_dup_threshold:
                    result.near_leakages.append(
                        {
                            "train_id": train_id,
                            "test_id": test_id,
                            "jaccard": round(sim, 4),
                        }
                    )

    # Opening diversity metric (first 4 normalized words in train)
    if by_split["train"]:
        openings = [
            " ".join(normalize_for_dedup(r["text"]).split()[:4]) for r in by_split["train"]
        ]
        result.opening_diversity_ratio = len(set(openings)) / max(1, len(openings))
        if len(by_split["train"]) >= 20 and result.opening_diversity_ratio < min_opening_diversity:
            result.warnings.append(
                f"Low train opening diversity ratio: {result.opening_diversity_ratio:.3f} "
                f"(< {min_opening_diversity:.2f})"
            )

    # Optional intra-split near-duplicate check (e.g. strict audit on new train batches)
    if check_intra_near_dups and by_split["train"]:
        tr_grams: list[tuple[str, set[str]]] = []
        tr_idx_map: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(by_split["train"]):
            rid = str(row.get("identifiant", idx))
            grams = char_ngrams(row["text"], n=5)
            cand_hits: Counter[int] = Counter()
            sampled = sorted(grams)[::4]
            for g in sampled:
                for prev in tr_idx_map.get(g, ()):
                    cand_hits[prev] += 1
            for prev_idx, hits in cand_hits.most_common(5):
                if hits < 3:
                    break
                prev_id, prev_grams = tr_grams[prev_idx]
                sim = jaccard_similarity(grams, prev_grams)
                if sim >= near_dup_threshold:
                    result.intra_near_duplicates.append(
                        {"id_a": prev_id, "id_b": rid, "jaccard": round(sim, 4)}
                    )
                    break
            tr_grams.append((rid, grams))
            for g in sampled:
                tr_idx_map[g].append(idx)

    result.split_counts = {k: len(v) for k, v in by_split.items()}
    result.team_counts = dict(teams)
    result.priority_counts = dict(priorities)
    result.language_counts = dict(languages)
    result.difficulty_counts = dict(difficulties)
    result.flag_true_counts = dict(flags_true)
    return result, by_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit mmBert-ticket-router dataset JSONL.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/audit_report.json"))
    parser.add_argument("--near-dup-threshold", type=float, default=0.75)
    parser.add_argument("--check-intra-near-dups", action="store_true")
    args = parser.parse_args()

    result, _ = audit_dataset_file(
        args.dataset,
        near_dup_threshold=args.near_dup_threshold,
        check_intra_near_dups=args.check_intra_near_dups,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
