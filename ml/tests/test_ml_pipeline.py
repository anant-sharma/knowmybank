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


def test_gold_queue_dedup_doc_cap_and_review_triage() -> None:
    from ml.datasets.build_extraction import EXTRACTION_SYSTEM_PROMPT, _stratified_select
    from ml.datasets.prepare_human_gold import prepare_human_gold_review

    items = [
        {"id": "a1", "bank_code": "HDFC", "doc_id": "d1", "page_number": 1, "signal_score": 110, "source_text": "Fee Rs 100"},
        {"id": "a2", "bank_code": "HDFC", "doc_id": "d1", "page_number": 2, "signal_score": 109, "source_text": "Fee Rs 200"},
        {"id": "a3", "bank_code": "HDFC", "doc_id": "d1", "page_number": 3, "signal_score": 108, "source_text": "Fee Rs 300"},
        {"id": "a4", "bank_code": "HDFC", "doc_id": "d2", "page_number": 1, "signal_score": 100, "source_text": "fee rs 100"},  # dup normalized
        {"id": "b1", "bank_code": "SBI", "doc_id": "s1", "page_number": 1, "signal_score": 90, "source_text": "SBI Fee Rs 50"},
    ]
    picked = _stratified_select(items, 5, max_per_doc=2, dedup_source_text=True)
    picked_ids = [p["id"] for p in picked]
    assert picked_ids == ["a1", "b1", "a2"], picked_ids

    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / "dataset_a"
        ds.mkdir()
        old_msg = [{"role": "system", "content": "OLD PROMPT"}, {"role": "user", "content": "u"}]

        def _row(rid: str, bank: str, doc: str, sha: str, text: str, *, ood: bool = False, title: str = "T", st: str = "soc_pdf"):
            return {
                "id": rid,
                "bank_code": bank,
                "doc_id": doc,
                "content_sha256": sha,
                "source_type": st,
                "product_category": "savings_account",
                "title": title,
                "page_number": 1,
                "signal_score": 100,
                "is_ood_holdout": ood,
                "char_count": len(text),
                "source_text": text,
                "label_source": "teacher_pending",
                "messages": [dict(m) for m in old_msg],
            }

        gold_rows = [
            _row("ext::k1::p1", "KOTAK", "k1", "shk1", "Same Kotak text", ood=True, title="Kotak Everyday Plus"),
            _row("ext::k2::p1", "KOTAK", "k2", "shk2", "Same   Kotak text", ood=True, title="Savings Account Fees and Charges 2026"),
            _row("ext::h1::p1", "HDFC", "h1", "sh_tr", "Train doc p1"),
            _row("ext::h1::p2", "HDFC", "h1", "sh_tr", "Train doc p2"),
            _row("ext::s1::p1", "SBI", "s1", "sh_unseen", "Unseen rejected doc"),
            _row("ext::s2::p1", "SBI", "s2", "sh_val", "Unseen val doc"),
        ]
        (ds / "human_gold_queue_400.jsonl").write_text("\n".join(json.dumps(r) for r in gold_rows) + "\n", encoding="utf-8")
        (ds / "accepted_train.jsonl").write_text(json.dumps(gold_rows[2]) + "\n", encoding="utf-8")
        (ds / "accepted_val.jsonl").write_text(json.dumps(gold_rows[5]) + "\n", encoding="utf-8")
        (ds / "accepted_test.jsonl").write_text("", encoding="utf-8")
        (ds / "accepted_ood.jsonl").write_text("", encoding="utf-8")
        (ds / "rejected_a.jsonl").write_text(
            json.dumps({"id": "ext::s1::p1", "errors": ["fact[0].excerpt_not_in_page"]}) + "\n",
            encoding="utf-8",
        )
        (ds / "rejected_a_ood.jsonl").write_text(
            json.dumps({"id": "ext::k2::p1", "errors": ["fact[0].value_numbers_not_in_excerpt:['500']"]}) + "\n",
            encoding="utf-8",
        )
        (ds / "raw_teacher_a.jsonl").write_text(
            json.dumps({"id": "ext::s1::p1", "teacher_model": "m", "teacher_output": '```json\n{"has_extractable_facts": false, "facts": []}\n```'}) + "\n",
            encoding="utf-8",
        )
        (ds / "raw_teacher_a_ood.jsonl").write_text("", encoding="utf-8")

        summary = prepare_human_gold_review(dataset_a_dir=ds)
        assert summary["system_prompts_synced"] == 6
        assert summary["duplicates_dropped"] == 1
        assert summary["dedup_log"][0]["kept_id"] == "ext::k2::p1"
        assert summary["slices"]["eval_ood_kotak_hsbc"]["count"] == 1
        assert summary["slices"]["eval_in_dist_unseen"]["count"] == 2
        assert summary["slices"]["audit_train_exposed"]["count"] == 2

        synced = [json.loads(l) for l in (ds / "human_gold_queue_400.jsonl").read_text().splitlines() if l.strip()]
        assert all(r["messages"][0]["content"] == EXTRACTION_SYSTEM_PROMPT for r in synced)

        unseen = [json.loads(l) for l in (ds / "gold_review" / "gold_eval_in_dist_unseen.jsonl").read_text().splitlines() if l.strip()]
        assert unseen[0]["id"] == "ext::s1::p1" and unseen[0]["priority_tier"] == "P1"
        assert unseen[0]["teacher_draft_parsed"] == {"has_extractable_facts": False, "facts": []}
        assert unseen[1]["id"] == "ext::s2::p1" and unseen[1]["priority_tier"] == "P3"


def run_all() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")


if __name__ == "__main__":
    run_all()
