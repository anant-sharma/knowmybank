"""Standalone deterministic PII redaction and leak checks for Stage 2 ML exports.

Mirrors data_extraction.privacy without requiring the data-extraction package
to be installed inside Kaggle or lightweight ML environments.
"""

from __future__ import annotations

import re

_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
_CVV_RE = re.compile(r"(?i)\b(cvv|cvc)\s*[:=-]?\s*\d{3,4}\b")
_OTP_RE = re.compile(r"(?i)\b(otp)\s*[:=-]?\s*\d{4,8}\b")


def is_luhn_valid(digits: str) -> bool:
    """Return True if the digit string passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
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


def find_pii_leaks(text: str) -> list[str]:
    """Return PII categories detected in text (must be empty before Kaggle upload)."""
    if not text:
        return []
    leaks: list[str] = []
    if _PAN_RE.search(text):
        leaks.append("pan")
    if _AADHAAR_RE.search(text):
        leaks.append("aadhaar")
    if _CVV_RE.search(text):
        leaks.append("cvv")
    if _OTP_RE.search(text):
        leaks.append("otp")
    for m in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[\s-]", "", m.group(0))
        if is_luhn_valid(digits):
            leaks.append("card_number")
            break
    return leaks
