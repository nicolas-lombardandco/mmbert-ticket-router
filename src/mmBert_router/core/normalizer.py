"""Stage 1A: Multilingual Unicode normalization and GDPR PII detection/masking.

All regular expressions are linear-time (ReDoS-safe) and return only PII type enums,
never raw sensitive values.
"""

from __future__ import annotations

import re
import unicodedata

from mmBert_router.core.domain import NormalizedTicket, PiiType

# Invisible / zero-width / bidirectional control characters commonly used for obfuscation
_INVISIBLE_CHARS = frozenset(
    {
        "\u200b",  # zero width space
        "\u200c",  # zero width non-joiner
        "\u200d",  # zero width joiner
        "\u200e",  # left-to-right mark
        "\u200f",  # right-to-left mark
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO
        "\u2060",  # word joiner
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
        "\ufeff",  # BOM
    }
)

_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_NEWLINES_RE = re.compile(r"\r\n?|\n{3,}")

# Linear-time PII regexes (no nested quantifiers)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b")
_IBAN_CANDIDATE_RE = re.compile(
    r"\b[A-Z]{2}[0-9]{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?\b"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_NIR_RE = re.compile(
    r"\b[12][ -]?\d{2}[ -]?(?:0[1-9]|1[0-2]|[2-9]\d)[ -]?"
    r"(?:\d{2}|2[AB])[ -]?\d{3}[ -]?\d{3}[ -]?\d{2}\b"
)
# Strict phone patterns: avoid SIRENs (9 digits), order IDs, dates, and codes
_PHONE_INTL_RE = re.compile(
    r"(?<![\w])(?:\+|00)[1-9]\d{0,2}(?:[ .-]\d{1,4}){2,5}(?!\w)(?! \d)(?!-\d)"
)
_PHONE_FR_RE = re.compile(r"(?<![\w])(?<!\d )(?<!\d-)0[1-9](?:[ .-]?\d{2}){4}(?!\w)(?! \d)(?!-\d)")


def normalize_text(raw_text: str) -> str:
    """Normalize text cleanly while preserving accents, punctuation, Latin and Arabic scripts."""
    nfkc = unicodedata.normalize("NFKC", raw_text)
    cleaned_chars: list[str] = []
    for ch in nfkc:
        if ch in _INVISIBLE_CHARS:
            continue
        code = ord(ch)
        if code == 0 or (code < 32 and ch not in {"\n", "\r", "\t"}) or code == 127:
            cleaned_chars.append(" ")
            continue
        if ch in {"\u2018", "\u2019", "\u02bc"}:
            cleaned_chars.append("'")
        elif ch in {"\u201c", "\u201d"}:
            cleaned_chars.append('"')
        elif ch == "\u00a0":
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    text = "".join(cleaned_chars)
    text = _NEWLINES_RE.sub("\n", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def is_valid_luhn(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = ord(ch) - 48
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def is_valid_iban(candidate: str) -> bool:
    """Validate an IBAN candidate using ISO 13616 mod-97 checksum."""
    compact = re.sub(r"[ -]", "", candidate).upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    rearranged = compact[4:] + compact[:4]
    remainder = 0
    for ch in rearranged:
        if ch.isdigit():
            remainder = (remainder * 10 + (ord(ch) - 48)) % 97
        else:
            val = ord(ch) - 55  # A=10 .. Z=35
            remainder = (remainder * 100 + val) % 97
    return remainder == 1


def is_valid_nir(candidate: str) -> bool:
    """Validate a 15-character French NIR (social security number) using mod-97 key."""
    compact = re.sub(r"[ -]", "", candidate).upper()
    if len(compact) != 15:
        return False
    base = compact[:13].replace("2A", "19").replace("2B", "18")
    key_str = compact[13:]
    if not (base.isdigit() and key_str.isdigit()):
        return False
    expected_key = 97 - (int(base) % 97)
    return int(key_str) == expected_key


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative approximation suitable for multilingual mmBERT subword counts
    words = len(text.split())
    return max(words, int(len(text) / 3.8))


def _truncate_for_model(text: str, max_tokens: int) -> tuple[str, bool, int]:
    """Head+tail truncation (75% head / 25% tail) to preserve end-of-ticket conclusions."""
    estimated = _estimate_tokens(text)
    if estimated <= max_tokens:
        return text, False, estimated
    max_chars = int(max_tokens * 3.8)
    head_chars = int(max_chars * 0.75)
    tail_chars = max_chars - head_chars
    head = text[:head_chars].rsplit(" ", 1)[0].strip() or text[:head_chars]
    tail = text[-tail_chars:].split(" ", 1)[-1].strip() if tail_chars > 0 else ""
    truncated = f"{head} ... {tail}".strip() if tail else head
    return truncated, True, max_tokens


def mask_pii(text: str) -> tuple[str, tuple[PiiType, ...]]:
    """Replace validated PII occurrences with typed placeholders.

    Returns the masked string and the deduplicated tuple of detected PiiType values.
    """
    detected: list[PiiType] = []

    def _record(pii_type: PiiType) -> None:
        if pii_type not in detected:
            detected.append(pii_type)

    # 1. IBAN (mod-97 validated)
    def _replace_iban(match: re.Match[str]) -> str:
        val = match.group(0)
        if is_valid_iban(val):
            _record(PiiType.IBAN)
            return "[IBAN_REDACTED]"
        return val

    masked = _IBAN_CANDIDATE_RE.sub(_replace_iban, text)

    # 2. Credit card (Luhn validated)
    def _replace_card(match: re.Match[str]) -> str:
        val = match.group(0)
        digits = re.sub(r"[ -]", "", val)
        if is_valid_luhn(digits):
            _record(PiiType.CREDIT_CARD)
            return "[CARD_REDACTED]"
        return val

    masked = _CARD_CANDIDATE_RE.sub(_replace_card, masked)

    # 3. Email
    def _replace_email(_match: re.Match[str]) -> str:
        _record(PiiType.EMAIL)
        return "[EMAIL_REDACTED]"

    masked = _EMAIL_RE.sub(_replace_email, masked)

    # 4. French NIR (15-char social security number with mod-97 key)
    def _replace_nir(match: re.Match[str]) -> str:
        val = match.group(0)
        if is_valid_nir(val):
            _record(PiiType.NIR)
            return "[NIR_REDACTED]"
        return val

    masked = _NIR_RE.sub(_replace_nir, masked)

    # 5. Strict phone numbers (international +/00 or French 10-digit 0[1-9]...)
    def _replace_phone_intl(match: re.Match[str]) -> str:
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if val.startswith("00"):
            digits = digits[2:]
        if 10 <= len(digits) <= 15:
            _record(PiiType.PHONE)
            return "[PHONE_REDACTED]"
        return val

    def _replace_phone_fr(match: re.Match[str]) -> str:
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if len(digits) == 10 and digits.startswith("0"):
            _record(PiiType.PHONE)
            return "[PHONE_REDACTED]"
        return val

    masked = _PHONE_INTL_RE.sub(_replace_phone_intl, masked)
    masked = _PHONE_FR_RE.sub(_replace_phone_fr, masked)

    return masked, tuple(detected)


def preprocess_ticket(raw_text: str, *, max_model_tokens: int = 256) -> NormalizedTicket:
    """Run Stage 1A normalization, PII masking, and model-token head+tail truncation."""
    raw_len = len(raw_text)
    cleaned = normalize_text(raw_text)
    masked_full, pii_types = mask_pii(cleaned)
    model_text, truncated, est_tokens = _truncate_for_model(cleaned, max_model_tokens)
    return NormalizedTicket(
        raw_char_count=raw_len,
        cleaned_text=model_text,
        masked_text=masked_full,
        detected_pii_types=pii_types,
        input_truncated=truncated,
        estimated_tokens=est_tokens,
        full_cleaned_text=cleaned,
    )
