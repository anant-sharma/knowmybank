"""Programmatic rejection-sampling verifiers for KnowMyBank datasets and evals."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from ml.privacy import find_pii_leaks
from ml.schemas import GroundedAnswerOutput, PageExtractionOutput, RouterToolCall

ALLOWED_PINECONE_FILTER_SOURCE_TYPES = {
    "mitc_pdf",
    "soc_pdf",
    "kfs_pdf",
    "official_terms_html",
    "product_html",
    "discovery_html",
    "manual_pdf",
    "manual_html",
}

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CURRENCY_OR_PCT_RE = re.compile(
    r"(?:₹|\bRs\.?\s*|\bINR\s*)\s*(\d[\d,]*(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


def normalize_for_match(text: str) -> str:
    """Collapse whitespace, quotes, and dashes for exact-ish substring verification."""
    s = text.lower()
    s = s.replace("\u00a0", " ").replace("\u200b", "")
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = s.replace("–", "-").replace("—", "-")
    s = s.replace("rs.", "rs").replace("₹", "inr ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (commas stripped, trailing .0 trimmed)."""
    nums: set[str] = set()
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(",", "")
        if "." in cleaned:
            cleaned = cleaned.rstrip("0").rstrip(".")
        if cleaned:
            nums.add(cleaned)
    return nums


def extract_currency_and_pct_numbers(text: str) -> set[str]:
    """Extract only explicit currency (₹/Rs./INR) and percentage (%) numeric values."""
    nums: set[str] = set()
    for cur, pct in _CURRENCY_OR_PCT_RE.findall(text):
        raw = (cur or pct).replace(",", "")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        if raw:
            nums.add(raw)
    return nums


def parse_json_payload(raw: str | dict[str, Any], model_cls: type[BaseModel]) -> tuple[BaseModel | None, str | None]:
    """Validate raw JSON string/dict against a Pydantic v2 schema."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return model_cls.model_validate(data), None
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        return None, str(exc)


def verify_extraction_output(
    output: PageExtractionOutput | str | dict[str, Any],
    source_page_text: str,
) -> tuple[bool, list[str]]:
    """Reject extraction records failing schema, excerpt grounding, numeric containment, or PII."""
    errors: list[str] = []
    if isinstance(output, (str, dict)):
        parsed, err = parse_json_payload(output, PageExtractionOutput)
        if err or parsed is None:
            return False, [f"schema_error: {err}"]
        output = parsed

    norm_page = normalize_for_match(source_page_text)
    if find_pii_leaks(output.model_dump_json()):
        errors.append("pii_leak_detected")

    if not output.has_extractable_facts and output.facts:
        errors.append("inconsistent_has_extractable_facts_false_with_facts")

    for idx, fact in enumerate(output.facts):
        norm_excerpt = normalize_for_match(fact.excerpt)
        if norm_excerpt not in norm_page:
            errors.append(f"fact[{idx}].excerpt_not_in_page")
            continue
        val_nums = extract_numbers(fact.value_text)
        exc_nums = extract_numbers(fact.excerpt)
        missing_nums = val_nums - exc_nums
        if missing_nums:
            errors.append(f"fact[{idx}].value_numbers_not_in_excerpt:{sorted(missing_nums)}")
        if fact.page_number != output.page_number:
            errors.append(f"fact[{idx}].page_number_mismatch:{fact.page_number}!={output.page_number}")

    return len(errors) == 0, errors


def verify_grounded_answer(
    output: GroundedAnswerOutput | str | dict[str, Any],
    context_text: str,
) -> tuple[bool, list[str]]:
    """Verify citations appear in supplied context and every ₹/% in answer is grounded."""
    errors: list[str] = []
    if isinstance(output, (str, dict)):
        parsed, err = parse_json_payload(output, GroundedAnswerOutput)
        if err or parsed is None:
            return False, [f"schema_error: {err}"]
        output = parsed

    if find_pii_leaks(output.model_dump_json()):
        errors.append("pii_leak_detected")

    norm_ctx = normalize_for_match(context_text)
    ctx_nums = extract_numbers(context_text)

    if output.status == "answered" and not output.citations:
        errors.append("answered_without_citations")

    if output.status == "abstained" and not output.abstain_reason:
        errors.append("abstained_without_reason")

    for idx, cit in enumerate(output.citations):
        if normalize_for_match(cit.quote) not in norm_ctx:
            errors.append(f"citation[{idx}].quote_not_in_context")

    ans_nums = extract_currency_and_pct_numbers(output.answer)
    # Allow standard statutory GST 18% only when context mentions GST
    if "18" in ans_nums and "gst" in norm_ctx and "18" not in ctx_nums:
        ans_nums.discard("18")
    ungrounded = ans_nums - ctx_nums
    if ungrounded:
        errors.append(f"ungrounded_numbers:{sorted(ungrounded)}")

    return len(errors) == 0, errors


def verify_router_call(output: RouterToolCall | str | dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate router JSON schema and Pinecone metadata filter keys."""
    errors: list[str] = []
    if isinstance(output, (str, dict)):
        parsed, err = parse_json_payload(output, RouterToolCall)
        if err or parsed is None:
            return False, [f"schema_error: {err}"]
        output = parsed

    if find_pii_leaks(output.model_dump_json()):
        errors.append("pii_leak_detected")

    invalid_src = set(output.source_types) - ALLOWED_PINECONE_FILTER_SOURCE_TYPES
    if invalid_src:
        errors.append(f"invalid_source_types:{sorted(invalid_src)}")

    if output.tool.value == "clarify" and not output.clarifying_question:
        errors.append("clarify_missing_question")

    return len(errors) == 0, errors
