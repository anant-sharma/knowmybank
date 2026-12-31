"""Deterministic PII and sensitive financial identifier redaction."""

from __future__ import annotations

import re

# PAN: 5 letters, 4 digits, 1 letter (Indian Permanent Account Number)
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
# Aadhaar: 12 digits optionally separated by spaces or hyphens (not starting with 0/1)
_AADHAAR_RE = re.compile(r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b")
# Candidate payment card numbers: 13-19 digits with optional spaces or hyphens
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
# Explicit CVV/CVC/OTP mentions
_CVV_RE = re.compile(r"(?i)\b(cvv|cvc)\s*[:=-]?\s*\d{3,4}\b")
_OTP_RE = re.compile(r"(?i)\b(otp)\s*[:=-]?\s*\d{4,8}\b")


def is_luhn_valid(digits: str) -> bool:
    """Return True if the digit string passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[\s-]", "", raw)
    if is_luhn_valid(digits):
        return "[REDACTED_CARD_NUMBER]"
    return raw


def redact_sensitive_text(text: str) -> str:
    """Redact Luhn-valid card numbers, CVVs, OTPs, PANs, and Aadhaar numbers."""
    if not text:
        return text
    cleaned = _CARD_CANDIDATE_RE.sub(_redact_card_match, text)
    cleaned = _PAN_RE.sub("[REDACTED_PAN]", cleaned)
    cleaned = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", cleaned)
    cleaned = _CVV_RE.sub(lambda m: f"{m.group(1)}: [REDACTED]", cleaned)
    cleaned = _OTP_RE.sub(lambda m: f"{m.group(1)}: [REDACTED]", cleaned)
    return cleaned
