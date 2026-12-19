"""Ollama adversarial red-teaming arena targeting hard negatives (never contaminates test split)."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from ml.audit_dataset import VALID_LANGUAGES, VALID_PRIORITIES, VALID_TEAMS, normalize_for_dedup

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_UNEXPECTED_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")

TRAP_FAMILIES: tuple[str, ...] = (
    "diplomatic_churn",
    "polite_legal_threat",
    "technical_lexical_false_positive",
    "calm_p1_outage",
    "fake_uppercase_urgency_p4",
    "harsh_factual_non_hostile_critique",
    "multi_topic_arbitration",
    "ambiguous_gray_zone",
)


def extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Safely extract a JSON object from an LLM response even when wrapped in <think> tags."""
    cleaned = _THINK_RE.sub("", raw_text).strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def validate_candidate(obj: dict[str, Any], test_norms: set[str]) -> bool:
    """Validate candidate schema, unexpected scripts, and test-split anti-contamination."""
    text = obj.get("text")
    decisions = obj.get("decisions")
    if not isinstance(text, str) or len(text.strip()) < 12 or not isinstance(decisions, dict):
        return False
    lang = decisions.get("language")
    if decisions.get("team") not in VALID_TEAMS:
        return False
    if decisions.get("priority") not in VALID_PRIORITIES:
        return False
    if lang not in VALID_LANGUAGES:
        return False
    if lang in {"fr", "en", "es"} and _UNEXPECTED_SCRIPT_RE.search(text):
        return False
    for flag in ("churn_risk", "legal_escalation", "hostility_abuse"):
        if not isinstance(decisions.get(flag), bool):
            return False
    return normalize_for_dedup(text) not in test_norms


def unload_ollama_model(base_url: str, model_name: str) -> None:
    """Ask Ollama to unload the model from VRAM cleanly."""
    try:
        with httpx.Client(timeout=10.0) as client:
            client.post(f"{base_url}/api/generate", json={"model": model_name, "keep_alive": 0})
    except httpx.HTTPError:
        pass


def _progress_bar(done: int, total: int, width: int = 24) -> str:
    ratio = done / max(1, total)
    filled = int(round(ratio * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {done:>2}/{total} ({int(ratio * 100):>3}%)"


def _rejection_reason(obj: dict[str, Any] | None, test_norms: set[str]) -> str | None:
    if obj is None:
        return "invalid_json"
    text = obj.get("text")
    decisions = obj.get("decisions")
    if not isinstance(text, str) or len(text.strip()) < 12 or not isinstance(decisions, dict):
        return "invalid_schema"
    lang = decisions.get("language")
    if decisions.get("team") not in VALID_TEAMS:
        return f"invalid_team({decisions.get('team')})"
    if decisions.get("priority") not in VALID_PRIORITIES:
        return f"invalid_priority({decisions.get('priority')})"
    if lang not in VALID_LANGUAGES:
        return f"invalid_lang({lang})"
    if lang in {"fr", "en", "es"} and _UNEXPECTED_SCRIPT_RE.search(text):
        return "unexpected_script"
    for flag in ("churn_risk", "legal_escalation", "hostility_abuse"):
        if not isinstance(decisions.get(flag), bool):
            return f"invalid_flag({flag})"
    if normalize_for_dedup(text) in test_norms:
        return "test_split_collision"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ollama adversarial red-teaming rounds.")
    parser.add_argument("--ollama-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--model", type=str, default="qwen4:35b-a3b")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_clean.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hard_negatives.jsonl"))
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    test_norms = set()
    for line in args.dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("split", "")).lower() == "test":
            test_norms.add(normalize_for_dedup(row["text"]))

    print(
        f"=== Red-Teaming Ollama ===\n"
        f"  Model   : {args.model}\n"
        f"  URL     : {args.ollama_url}\n"
        f"  Rounds  : {args.rounds} (timeout={args.timeout:.0f}s/round)\n"
        f"  Test guard : {len(test_norms)} test tickets loaded (anti-contamination)\n"
        f"  Output  : {args.output}\n",
        flush=True,
    )

    accepted: list[dict[str, Any]] = []
    rejected_reasons: Counter[str] = Counter()
    team_counts: Counter[str] = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with (
            httpx.Client(timeout=args.timeout) as client,
            args.output.open("w", encoding="utf-8") as fh,
        ):
            for idx in range(args.rounds):
                family = TRAP_FAMILIES[idx % len(TRAP_FAMILIES)]
                print(
                    f"{_progress_bar(idx, args.rounds)} | Generating '{family}'...",
                    end="",
                    flush=True,
                )
                prompt = (
                    f"Generate ONE realistic French customer support ticket illustrating '{family}'. "
                    "Return STRICT JSON ONLY matching:\n"
                    '{"text": "...", "decisions": {"team": "facturation|support_technique|securite_rgpd|commercial|litige_juridique|autre", '
                    '"priority": "P1|P2|P3|P4", "churn_risk": false, "legal_escalation": false, '
                    '"hostility_abuse": false, "language": "fr"}}'
                )
                t_r0 = time.perf_counter()
                try:
                    resp = client.post(
                        f"{args.ollama_url}/api/generate",
                        json={"model": args.model, "prompt": prompt, "stream": False},
                    )
                    resp.raise_for_status()
                except httpx.HTTPError as exc:
                    print(f" ERROR ({time.perf_counter() - t_r0:.1f}s): {exc}", flush=True)
                    rejected_reasons["ollama_http_error"] += 1
                    break

                elapsed_r = time.perf_counter() - t_r0
                parsed = extract_json_payload(resp.json().get("response", ""))
                reason = _rejection_reason(parsed, test_norms)
                if reason is None and parsed is not None:
                    parsed["metadata"] = {"source": "ollama_red_team", "trap_family": family}
                    accepted.append(parsed)
                    fh.write(json.dumps(parsed, ensure_ascii=False) + "\n")
                    fh.flush()
                    dec = parsed["decisions"]
                    team_counts[dec["team"]] += 1
                    flags = [
                        f for f in ("churn_risk", "legal_escalation", "hostility_abuse") if dec[f]
                    ]
                    snippet = parsed["text"].replace("\n", " ")[:72]
                    print(
                        f" OK ({elapsed_r:.1f}s) -> {dec['team']} {dec['priority']} "
                        f"flags={flags} | \"{snippet}...\"",
                        flush=True,
                    )
                else:
                    rejected_reasons[reason or "unknown"] += 1
                    print(f" REJECTED ({elapsed_r:.1f}s): {reason}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted by user — partial results preserved.", flush=True)
    finally:
        print("Unloading Ollama model from VRAM...", flush=True)
        unload_ollama_model(args.ollama_url, args.model)

    total_s = time.perf_counter() - t_start
    print(
        f"\n{_progress_bar(len(accepted) + sum(rejected_reasons.values()), args.rounds)} DONE "
        f"in {total_s:.1f}s\n"
        f"  Accepted : {len(accepted)} -> {args.output}\n"
        f"  Rejected : {dict(rejected_reasons) if rejected_reasons else 'none'}\n"
        f"  Teams    : {dict(team_counts) if team_counts else 'none'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
