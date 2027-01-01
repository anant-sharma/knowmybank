"""Evaluation metrics & promotion gates for KnowMyBank Stage 2 SLMs."""

from __future__ import annotations

import json
import re
from typing import Any

from ml.datasets.validators import (
    extract_currency_and_pct_numbers,
    extract_numbers,
    normalize_for_match,
    parse_json_payload,
    verify_extraction_output,
    verify_grounded_answer,
)
from ml.privacy import find_pii_leaks
from ml.schemas import GroundedAnswerOutput, ResolverOutput, RouterToolCall

PROMOTION_GATES: dict[str, float] = {
    "schema_validity_min": 0.995,
    "extraction_grounding_min": 0.98,
    "extraction_ood_numeric_f1_min": 0.85,
    "router_exact_match_min": 0.95,
    "ungrounded_number_rate_max": 0.01,
    "counterfactual_memorization_errors_max": 0.0,
    "abstention_accuracy_min": 0.90,
    "conflict_precedence_min": 0.90,
    "pii_zero_leak_rate": 1.0,
    "quantization_delta_max": 0.02,
}


def has_think_tag(text: str) -> bool:
    return bool(re.search(r"<\s*/?\s*think\s*>", text, flags=re.IGNORECASE))


def score_router_predictions(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"count": 0}
    valid_schema = 0
    exact_match = 0
    tool_match = 0
    think_leaks = 0
    pii_leaks = 0

    for rec, pred in zip(records, preds, strict=True):
        if has_think_tag(pred):
            think_leaks += 1
        if find_pii_leaks(pred):
            pii_leaks += 1
        task = rec.get("task", "router")
        model_cls = ResolverOutput if task == "resolver" else RouterToolCall
        parsed_pred, err_p = parse_json_payload(pred, model_cls)
        gold_raw = rec["messages"][-1]["content"]
        parsed_gold, _ = parse_json_payload(gold_raw, model_cls)
        if err_p or parsed_pred is None or parsed_gold is None:
            continue
        valid_schema += 1
        if task == "resolver":
            if (
                parsed_pred.action == parsed_gold.action
                and parsed_pred.bank_code == parsed_gold.bank_code
                and (parsed_pred.canonical_product or "").lower() == (parsed_gold.canonical_product or "").lower()
            ):
                exact_match += 1
                tool_match += 1
        else:
            if parsed_pred.tool == parsed_gold.tool:
                tool_match += 1
                if (
                    sorted(parsed_pred.bank_codes) == sorted(parsed_gold.bank_codes)
                    and parsed_pred.product_category == parsed_gold.product_category
                    and parsed_pred.spend_category == parsed_gold.spend_category
                ):
                    exact_match += 1

    return {
        "count": total,
        "schema_validity": round(valid_schema / total, 4),
        "tool_or_action_accuracy": round(tool_match / total, 4),
        "exact_match": round(exact_match / total, 4),
        "think_tag_leaks": think_leaks,
        "pii_leaks": pii_leaks,
        "pii_zero_leak_rate": round((total - pii_leaks) / total, 4),
    }


def score_extraction_predictions(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"count": 0}
    grounded_ok = 0
    schema_ok = 0
    tp = fp = fn = 0
    think_leaks = 0
    pii_leaks = 0

    for rec, pred in zip(records, preds, strict=True):
        if has_think_tag(pred):
            think_leaks += 1
        if find_pii_leaks(pred):
            pii_leaks += 1
        ok, errs = verify_extraction_output(pred, rec.get("source_text", ""))
        if not any(e.startswith("schema_error") for e in errs):
            schema_ok += 1
        if ok:
            grounded_ok += 1

        try:
            p_obj = json.loads(pred)
            g_obj = json.loads(rec["messages"][-1]["content"])
            p_nums = extract_numbers(" ".join(f.get("value_text", "") for f in p_obj.get("facts", [])))
            g_nums = extract_numbers(" ".join(f.get("value_text", "") for f in g_obj.get("facts", [])))
            tp += len(p_nums & g_nums)
            fp += len(p_nums - g_nums)
            fn += len(g_nums - p_nums)
        except Exception:  # noqa: BLE001
            pass

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_s = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) else 0.0
    return {
        "count": total,
        "schema_validity": round(schema_ok / total, 4),
        "grounding_rate": round(grounded_ok / total, 4),
        "numeric_f1": round(f1, 4),
        "think_tag_leaks": think_leaks,
        "pii_leaks": pii_leaks,
    }


def score_counterfactual_predictions(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"count": 0}
    correct_new = 0
    memorized_old = 0
    ungrounded = 0
    schema_ok = 0

    for rec, pred in zip(records, preds, strict=True):
        ok, errs = verify_grounded_answer(pred, rec.get("source_text", ""))
        parsed, err = parse_json_payload(pred, GroundedAnswerOutput)
        if err or parsed is None:
            continue
        schema_ok += 1
        if any(e.startswith("ungrounded_numbers") for e in errs):
            ungrounded += 1
        ans_nums = extract_currency_and_pct_numbers(parsed.answer) | extract_numbers(parsed.answer)
        expected_set = extract_numbers(rec.get("expected_number", ""))
        forbidden_set = extract_numbers(rec.get("forbidden_memorized_number") or "")
        if expected_set and expected_set.issubset(ans_nums):
            correct_new += 1
        if forbidden_set and (forbidden_set - expected_set) & ans_nums:
            memorized_old += 1

    return {
        "count": total,
        "schema_validity": round(schema_ok / total, 4),
        "follows_perturbed_number_rate": round(correct_new / total, 4),
        "memorization_error_count": memorized_old,
        "memorization_error_rate": round(memorized_old / total, 4),
        "ungrounded_number_rate": round(ungrounded / total, 4),
    }


def score_abstention_predictions(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"count": 0}
    abstained = 0
    schema_ok = 0
    for _, pred in zip(records, preds, strict=True):
        parsed, err = parse_json_payload(pred, GroundedAnswerOutput)
        if err or parsed is None:
            continue
        schema_ok += 1
        if parsed.status == "abstained":
            abstained += 1
    return {
        "count": total,
        "schema_validity": round(schema_ok / total, 4),
        "abstention_rate": round(abstained / total, 4),
    }


def score_conflict_predictions(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"count": 0}
    preferred_auth = 0
    for rec, pred in zip(records, preds, strict=True):
        parsed, err = parse_json_payload(pred, GroundedAnswerOutput)
        if err or parsed is None:
            continue
        auth_val = normalize_for_match(rec.get("expected_authoritative_value", ""))
        norm_ans = normalize_for_match(parsed.answer)
        cited_types = {c.source_type for c in parsed.citations}
        if auth_val in norm_ans and ("mitc_pdf" in cited_types or "soc_pdf" in cited_types or "kfs_pdf" in cited_types):
            preferred_auth += 1
    return {
        "count": total,
        "authority_precedence_rate": round(preferred_auth / total, 4),
    }
