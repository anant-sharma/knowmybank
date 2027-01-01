"""Unit & hygiene tests for KnowMyBank Stage 2 ML pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ml.datasets.build_router import build_router_and_resolver_datasets
from ml.datasets.build_synthesis import (
    build_abstention_examples,
    build_conflict_precedence_tests,
    build_counterfactual_swap_tests,
)
from ml.datasets.curate import classify_document, resolve_host_snapshot_dir
from ml.datasets.split import assert_no_ood_leakage, assign_group_split
from ml.datasets.validators import (
    verify_extraction_output,
    verify_grounded_answer,
    verify_router_call,
)
from ml.evals.metrics import (
    score_abstention_predictions,
    score_conflict_predictions,
    score_counterfactual_predictions,
    score_router_predictions,
)
from ml.privacy import find_pii_leaks, redact_sensitive_text
from ml.schemas import (
    OOD_HOLDOUT_BANKS,
    Citation,
    FactType,
    ExtractedFact,
    GroundedAnswerOutput,
    PageExtractionOutput,
    ProductCategory,
    RouterToolCall,
    ToolName,
    export_json_schemas,
)


def test_pii_redaction_and_leak_detection() -> None:
    sample = "Sample PAN ABCDE1234F Aadhaar 2345 6789 0123 CVV: 123 OTP 456789 Card 4111 1111 1111 1111"
    assert set(find_pii_leaks(sample)) == {"pan", "aadhaar", "cvv", "otp", "card_number"}
    cleaned = redact_sensitive_text(sample)
    assert find_pii_leaks(cleaned) == []


def test_curate_rules_allowlist_and_axis_pdf_title_guard() -> None:
    # IndusInd corporate-path savings account SOC must be KEPT
    keep, reason = classify_document(
        {
            "crawl_status": "fetched",
            "source_url": "https://www.indusind.bank.in/content/dam/indusind-corporate/schedule-of-charges/savings-account/IB_SOC.pdf",
            "source_type": "soc_pdf",
            "product_category": "savings_account",
            "pages_parsed": 5,
            "vectors_upserted": 12,
        },
        title="IndusInd Privilege SOC",
        parsed_md="A" * 500,
    )
    assert keep and reason == "allowlist_retail_soc"

    # Axis Atlas PDF with stale CMS title containing 'Merchant' MUST be KEPT
    keep, reason = classify_document(
        {
            "crawl_status": "fetched",
            "source_url": "https://www.axis.bank.in/docs/default-source/default-document-library/terms-and-conditions-for-revision-of-axis-atlas-credit-card.pdf",
            "source_type": "mitc_pdf",
            "product_category": "credit_card",
            "pages_parsed": 4,
            "vectors_upserted": 10,
        },
        title="MAB CA Synergy Merchant Cashback Offer - Axis Bank",
        parsed_md="B" * 500,
    )
    assert keep and reason == "kept_retail"

    # Regional language PDF must be DROPPED
    keep, reason = classify_document(
        {
            "crawl_status": "fetched",
            "source_url": "https://www.rbl.bank.in/mitc-konkani.pdf",
            "source_type": "mitc_pdf",
            "product_category": "credit_card",
            "pages_parsed": 3,
            "vectors_upserted": 5,
        },
        parsed_md="C" * 500,
    )
    assert not keep and reason == "regional_language"

    # Stale 2016 T&C must be DROPPED
    keep, reason = classify_document(
        {
            "crawl_status": "fetched",
            "source_url": "https://www.sbicard.com/docs/elite-terms-and-conditions-2016.pdf",
            "source_type": "mitc_pdf",
            "product_category": "credit_card",
            "pages_parsed": 20,
            "vectors_upserted": 97,
        },
        parsed_md="D" * 500,
    )
    assert not keep and reason == "stale_2016"


def test_extraction_validator_grounding_and_numbers() -> None:
    page = "Annual membership fee for Regalia Gold is Rs. 2,500 + applicable GST. Forex markup is 2% + GST."
    good = PageExtractionOutput(
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
        page_number=2,
        has_extractable_facts=True,
        facts=[
            ExtractedFact(
                fact_type=FactType.ANNUAL_FEE,
                product_name="Regalia Gold",
                value_text="Rs. 2,500",
                unit="INR",
                gst_exclusive=True,
                page_number=2,
                excerpt="Annual membership fee for Regalia Gold is Rs. 2,500 + applicable GST.",
            )
        ],
    )
    ok, errs = verify_extraction_output(good, page)
    assert ok, errs

    # Bad excerpt (hallucinated number 3,250)
    bad = good.model_copy(deep=True)
    bad.facts[0].value_text = "Rs. 3,250"
    ok, errs = verify_extraction_output(bad, page)
    assert not ok and any("value_numbers_not_in_excerpt" in e for e in errs)


def test_grounded_answer_validator_and_gst_rule() -> None:
    ctx = "Annual fee is Rs. 2,500 + GST. Forex markup 2.0%."
    good = GroundedAnswerOutput(
        status="answered",
        answer="The annual fee is Rs. 2,500 plus 18% GST and forex markup is 2.0%.",
        citations=[Citation(doc_id="d1", bank_code="HDFC", source_type="mitc_pdf", page_number=1, quote="Annual fee is Rs. 2,500 + GST.")],
    )
    ok, errs = verify_grounded_answer(good, ctx)
    assert ok, errs

    halluc = good.model_copy(update={"answer": "The annual fee is Rs. 9,999."})
    ok, errs = verify_grounded_answer(halluc, ctx)
    assert not ok and any("ungrounded_numbers" in e for e in errs)


def test_split_hygiene_zero_leakage_and_ood_isolation() -> None:
    records = [
        {"id": "1", "bank_code": "HDFC", "content_sha256": "aaa"},
        {"id": "2", "bank_code": "HDFC", "content_sha256": "aaa"},
        {"id": "3", "bank_code": "SBI", "content_sha256": "bbb"},
        {"id": "4", "bank_code": "KOTAK", "content_sha256": "ccc"},
        {"id": "5", "bank_code": "HSBC", "content_sha256": "ddd"},
    ]
    buckets, _ = assign_group_split(records, ood_banks=OOD_HOLDOUT_BANKS)
    assert_no_ood_leakage(buckets["train"], OOD_HOLDOUT_BANKS)
    assert_no_ood_leakage(buckets["val"], OOD_HOLDOUT_BANKS)
    assert_no_ood_leakage(buckets["test"], OOD_HOLDOUT_BANKS)
    assert {r["bank_code"] for r in buckets["test_ood"]} == {"KOTAK", "HSBC"}


def test_router_builder_and_eval_metrics_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest = tmp_path / "curated.jsonl"
        manifest.write_text(
            "\n".join(
                [
                    json.dumps({"bank_code": "HDFC", "product_category": "credit_card", "title": "Regalia Gold Credit Card", "source_url": "https://hdfc.bank.in/regalia-gold"}),
                    json.dumps({"bank_code": "SBI", "product_category": "credit_card", "title": "Cashback SBI Card", "source_url": "https://sbicard.com/cashback"}),
                    json.dumps({"bank_code": "KOTAK", "product_category": "savings_account", "title": "Kotak 811 Edge", "source_url": "https://kotak.bank.in/811-edge"}),
                ]
            ),
            encoding="utf-8",
        )
        rep = build_router_and_resolver_datasets(curated_manifest_path=manifest, output_dir=tmp_path / "bc")
        assert rep["total_rows"] > 0

        # Router gold vs self should score 1.0
        test_rows = [json.loads(l) for l in (tmp_path / "bc" / "router_test_ood.jsonl").read_text().splitlines() if l.strip()]
        assert test_rows
        metrics = score_router_predictions(test_rows, [r["messages"][-1]["content"] for r in test_rows])
        assert metrics["schema_validity"] == 1.0 and metrics["think_tag_leaks"] == 0

        # Counterfactual, abstention, conflict gold checks
        cf = build_counterfactual_swap_tests(count=12)
        cf_m = score_counterfactual_predictions(cf, [r["messages"][-1]["content"] for r in cf])
        assert cf_m["follows_perturbed_number_rate"] == 1.0 and cf_m["memorization_error_count"] == 0

        ab = build_abstention_examples(tmp_path / "none.jsonl")
        ab_m = score_abstention_predictions(ab, [r["messages"][-1]["content"] for r in ab])
        assert ab_m["abstention_rate"] == 1.0

        conf = build_conflict_precedence_tests()
        conf_m = score_conflict_predictions(conf, [r["messages"][-1]["content"] for r in conf])
        assert conf_m["authority_precedence_rate"] == 1.0

        # Schema export
        schemas = export_json_schemas(tmp_path / "schemas")
        assert len(schemas) == 4


def test_router_validator_rejects_bad_source_type() -> None:
    call = RouterToolCall(tool=ToolName.SEARCH_CHARGES, source_types=["fake_blog"])
    ok, errs = verify_router_call(call)
    assert not ok and any("invalid_source_types" in e for e in errs)
    assert resolve_host_snapshot_dir("/nonexistent/x", Path("/tmp")) is None


def test_teacher_rate_limiter_and_json_cleaning() -> None:
    from ml.datasets.teacher_bootstrap import (
        RateLimiter,
        clean_teacher_json_text,
        parse_retry_after_seconds,
        verify_and_filter_responses,
    )

    # Deterministic fake clock verifies RPM pacing
    t = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return t[0]

    def sleeper(s: float) -> None:
        sleeps.append(round(s, 3))
        t[0] += s

    rl = RateLimiter(rpm=30.0, clock=clock, sleeper=sleeper)
    rl.wait()
    rl.wait()
    rl.push_back(5.0)
    rl.wait()
    assert sleeps == [2.0, 5.0], sleeps

    assert parse_retry_after_seconds("12.5") == 12.5
    assert parse_retry_after_seconds("invalid") is None
    assert parse_retry_after_seconds(None) is None

    fenced = '<think>reasoning</think>\n```json\n{"ok": true}\n```'
    assert clean_teacher_json_text(fenced) == '{"ok": true}'

    # End-to-end verify_and_filter_responses with Unicode line separator inside JSON string
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        resp_file = p / "raw.jsonl"
        ctx = "Annual fee is Rs. 2,500 + GST.\u2028Forex markup 2%."
        good_json = json.dumps(
            {
                "status": "answered",
                "answer": "Annual fee is Rs. 2,500 + GST.",
                "citations": [
                    {"doc_id": "d1", "bank_code": "HDFC", "source_type": "mitc_pdf", "page_number": 1, "quote": "Annual fee is Rs. 2,500 + GST."}
                ],
            }
        )
        bad_json = json.dumps({"status": "answered", "answer": "Annual fee is Rs. 9,999.", "citations": []})
        with resp_file.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "1", "bank_code": "HDFC", "source_text": ctx, "teacher_output": f"<think>x</think>```json\n{good_json}\n```", "messages": [{"role": "user", "content": "q"}]}) + "\n")
            fh.write(json.dumps({"id": "2", "bank_code": "HDFC", "source_text": ctx, "teacher_output": bad_json, "messages": [{"role": "user", "content": "q"}]}) + "\n")
        stats = verify_and_filter_responses(
            task="synthesis",
            responses_jsonl=resp_file,
            accepted_output=p / "acc.jsonl",
            rejected_output=p / "rej.jsonl",
        )
        assert stats["accepted"] == 1 and stats["rejected"] == 1 and stats["pass_rate"] == 0.5


def run_all() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")


if __name__ == "__main__":
    run_all()
