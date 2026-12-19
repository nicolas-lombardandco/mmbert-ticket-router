"""Stage 1A configurable text hygiene (pure stdlib, zero hardcoded business rules).

Loads versioned JSON rules (config/hygiene_rules.json) with strict schema & anti-ReDoS
validation, then applies in order:
1. Trailing legal disclaimer stripping (only beyond min_start_ratio)
2. Structural log block compaction ([LOG_BLOCK: N lines])
3. Quoted/forwarded thread deprioritization (kept for budget remainder, never blindly dropped)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmBert_router.core.policy import PolicyValidationError

_MAX_PATTERN_LEN = 320
# Reject obvious catastrophic backtracking shapes like (a+)+, (a*)*, (a|a)+
_REDOS_RISK_RE = re.compile(r"\([^)]*[+*][^)]*\)[+*]|\([^)]*\|[^)]*\)[+*]{1,2}\s*[+*]")


def compile_safe_regex(pattern: str, *, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    """Validate pattern length, anti-ReDoS heuristic, and compile strictly."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise PolicyValidationError("Regex pattern must be a non-empty string.")
    if len(pattern) > _MAX_PATTERN_LEN:
        raise PolicyValidationError(
            f"Regex pattern exceeds max allowed length ({_MAX_PATTERN_LEN}): {pattern[:40]}..."
        )
    if _REDOS_RISK_RE.search(pattern):
        raise PolicyValidationError(f"Potential ReDoS nested quantifier rejected: {pattern!r}")
    try:
        return re.compile(pattern, flags)
    except re.error as exc:
        raise PolicyValidationError(f"Invalid regex pattern {pattern!r}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class LegalDisclaimerConfig:
    enabled: bool = False
    min_start_ratio: float = 0.55
    tag: str = "legal_disclaimer_stripped"
    patterns: tuple[re.Pattern[str], ...] = ()


@dataclass(frozen=True, slots=True)
class QuotedThreadConfig:
    enabled: bool = False
    policy: str = "deprioritize_not_drop"
    tag: str = "quoted_thread_deprioritized"
    separators: tuple[re.Pattern[str], ...] = ()


@dataclass(frozen=True, slots=True)
class LogBlockConfig:
    enabled: bool = False
    min_consecutive_lines: int = 3
    tag: str = "log_block_compacted"
    placeholder: str = "[LOG_BLOCK: {count} lines]"
    line_patterns: tuple[re.Pattern[str], ...] = ()


@dataclass(frozen=True, slots=True)
class HygieneRules:
    version: str = "0.0.0"
    legal_disclaimers: LegalDisclaimerConfig = LegalDisclaimerConfig()
    quoted_threads: QuotedThreadConfig = QuotedThreadConfig()
    log_blocks: LogBlockConfig = LogBlockConfig()


@dataclass(frozen=True, slots=True)
class HygieneResult:
    cleaned_text: str
    main_body: str
    quoted_tail: str
    hygiene_applied: tuple[str, ...]


_ALLOWED_TOP_KEYS = {"version", "legal_disclaimers", "quoted_threads", "log_blocks"}


def load_hygiene_rules(path: Path) -> HygieneRules:
    """Load and strictly validate config/hygiene_rules.json."""
    if not path.is_file():
        raise PolicyValidationError(f"Hygiene rules file not found: {path}")
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyValidationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyValidationError(f"Hygiene rules root must be a JSON object in {path}.")
    unknown = set(raw.keys()) - _ALLOWED_TOP_KEYS
    if unknown:
        raise PolicyValidationError(f"Unknown top-level keys in hygiene rules: {sorted(unknown)}")

    version = str(raw.get("version", "1.0.0"))

    # legal_disclaimers
    ld_raw = raw.get("legal_disclaimers", {}) or {}
    if not isinstance(ld_raw, dict):
        raise PolicyValidationError("legal_disclaimers must be an object.")
    min_ratio = float(ld_raw.get("min_start_ratio", 0.55))
    if not (0.0 <= min_ratio <= 1.0):
        raise PolicyValidationError("legal_disclaimers.min_start_ratio must be in [0.0, 1.0].")
    ld_cfg = LegalDisclaimerConfig(
        enabled=bool(ld_raw.get("enabled", False)),
        min_start_ratio=min_ratio,
        tag=str(ld_raw.get("tag", "legal_disclaimer_stripped")),
        patterns=tuple(
            compile_safe_regex(p, flags=re.IGNORECASE) for p in ld_raw.get("patterns", [])
        ),
    )

    # quoted_threads
    qt_raw = raw.get("quoted_threads", {}) or {}
    if not isinstance(qt_raw, dict):
        raise PolicyValidationError("quoted_threads must be an object.")
    policy = str(qt_raw.get("policy", "deprioritize_not_drop"))
    if policy not in {"deprioritize_not_drop", "keep"}:
        raise PolicyValidationError(f"Unsupported quoted_threads.policy: {policy!r}")
    qt_cfg = QuotedThreadConfig(
        enabled=bool(qt_raw.get("enabled", False)),
        policy=policy,
        tag=str(qt_raw.get("tag", "quoted_thread_deprioritized")),
        separators=tuple(
            compile_safe_regex(p, flags=re.IGNORECASE | re.MULTILINE)
            for p in qt_raw.get("separators", [])
        ),
    )

    # log_blocks
    lb_raw = raw.get("log_blocks", {}) or {}
    if not isinstance(lb_raw, dict):
        raise PolicyValidationError("log_blocks must be an object.")
    min_lines = int(lb_raw.get("min_consecutive_lines", 3))
    if min_lines < 2:
        raise PolicyValidationError("log_blocks.min_consecutive_lines must be >= 2.")
    lb_cfg = LogBlockConfig(
        enabled=bool(lb_raw.get("enabled", False)),
        min_consecutive_lines=min_lines,
        tag=str(lb_raw.get("tag", "log_block_compacted")),
        placeholder=str(lb_raw.get("placeholder", "[LOG_BLOCK: {count} lines]")),
        line_patterns=tuple(
            compile_safe_regex(p, flags=re.IGNORECASE) for p in lb_raw.get("line_patterns", [])
        ),
    )

    return HygieneRules(
        version=version,
        legal_disclaimers=ld_cfg,
        quoted_threads=qt_cfg,
        log_blocks=lb_cfg,
    )


def _strip_trailing_disclaimer(text: str, cfg: LegalDisclaimerConfig) -> tuple[str, bool]:
    if not cfg.enabled or not cfg.patterns or not text:
        return text, False
    min_pos = int(len(text) * cfg.min_start_ratio)
    earliest_cut: int | None = None
    for pat in cfg.patterns:
        for m in pat.finditer(text):
            if m.start() >= min_pos:
                # Prefer cutting from start of paragraph/line containing the disclaimer
                line_start = text.rfind("\n", 0, m.start())
                cut = line_start if line_start >= min_pos else m.start()
                if earliest_cut is None or cut < earliest_cut:
                    earliest_cut = cut
                break
    if earliest_cut is None:
        return text, False
    trimmed = text[:earliest_cut].rstrip()
    if not trimmed:
        return text, False
    return trimmed, True


def _compact_log_blocks(text: str, cfg: LogBlockConfig) -> tuple[str, bool]:
    if not cfg.enabled or not cfg.line_patterns or not text:
        return text, False
    lines = text.split("\n")
    out: list[str] = []
    run: list[str] = []
    applied = False

    def _is_log_line(line: str) -> bool:
        if not line.strip():
            return False
        return any(p.search(line) for p in cfg.line_patterns)

    def _flush() -> None:
        nonlocal applied
        if len(run) >= cfg.min_consecutive_lines:
            out.append(cfg.placeholder.format(count=len(run)))
            applied = True
        else:
            out.extend(run)
        run.clear()

    for line in lines:
        if _is_log_line(line):
            run.append(line)
        else:
            _flush()
            out.append(line)
    _flush()
    return "\n".join(out), applied


def _split_quoted_thread(text: str, cfg: QuotedThreadConfig) -> tuple[str, str, bool]:
    if not cfg.enabled or cfg.policy != "deprioritize_not_drop" or not cfg.separators or not text:
        return text, "", False
    earliest: int | None = None
    for pat in cfg.separators:
        m = pat.search(text)
        if m is not None and m.start() > 0 and (earliest is None or m.start() < earliest):
            earliest = m.start()
    if earliest is None:
        return text, "", False
    main = text[:earliest].rstrip()
    quoted = text[earliest:].strip()
    if not main or not quoted:
        return text, "", False
    return main, quoted, True


def apply_hygiene(
    text: str,
    rules: HygieneRules | None,
    *,
    enabled: bool = True,
) -> HygieneResult:
    """Apply Stage 1A configurable hygiene without dropping main ticket intent."""
    if not enabled or rules is None or not text:
        return HygieneResult(
            cleaned_text=text,
            main_body=text,
            quoted_tail="",
            hygiene_applied=(),
        )
    applied: list[str] = []
    cur = text

    cur, stripped = _strip_trailing_disclaimer(cur, rules.legal_disclaimers)
    if stripped:
        applied.append(rules.legal_disclaimers.tag)

    cur, compacted = _compact_log_blocks(cur, rules.log_blocks)
    if compacted:
        applied.append(rules.log_blocks.tag)

    main_body, quoted_tail, split_ok = _split_quoted_thread(cur, rules.quoted_threads)
    if split_ok:
        applied.append(rules.quoted_threads.tag)

    combined = f"{main_body}\n{quoted_tail}".strip() if quoted_tail else main_body
    return HygieneResult(
        cleaned_text=combined,
        main_body=main_body,
        quoted_tail=quoted_tail,
        hygiene_applied=tuple(applied),
    )
