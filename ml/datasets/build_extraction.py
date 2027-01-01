"""Dataset A builder: prepares curated page extraction prompts & prioritized human gold queue.

Reads curated_manifest.jsonl + snapshot metadata.json files (never mutates extracted-data/),
re-redacts PII, prioritizes high-signal MITC/SOC/KFS/table pages, isolates OOD holdout banks
(KOTAK + HSBC), and emits:
  - teacher_prompts_dataset_a.jsonl     (in-dist prompt queue for Option 1 offline teacher)
  - teacher_prompts_ood_kotak_hsbc.jsonl (OOD eval prompt queue — NEVER trained on)
  - human_gold_queue_400.jsonl          (stratified 400-page queue: 300 in-dist + 100 KOTAK/HSBC)
  - dataset_a_prep_report.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ml.datasets.curate import score_page_signal
from ml.privacy import find_pii_leaks, redact_sensitive_text
from ml.schemas import NON_THINKING_SYSTEM_NOTE, OOD_HOLDOUT_BANKS, PageExtractionOutput

EXTRACTION_SYSTEM_PROMPT = (
    "You are KnowMyBank's structured banking fact extractor. "
    "Extract ONLY facts explicitly stated on the provided official Indian bank page into JSON "
    "matching PageExtractionOutput. Every `excerpt` MUST be a verbatim contiguous substring copied exactly "
    "from a single line or table row of the page text (never merge separated columns/lines or insert '|' "
    "separators not present in the source), and every number in `value_text` MUST appear inside `excerpt` "
    "(keep units like 'lakh'/'crore' as written; do NOT expand '2 lakh' into '200000'). "
    "Focus on concrete fees, charges, limits, rates, waivers, rewards, caps, and exclusions (skip generic glossary prose). "
    "Return at most 15 highest-signal facts per page so JSON stays concise and fits context limits. "
    "Preserve GST exclusivity (+ GST / excluding GST -> gst_exclusive=true; inclusive -> false), "
    "location tiers (metro/urban/semi_urban/rural), and card networks (visa/mastercard/rupay/amex/diners). "
    "If the page has no extractable fees, limits, rewards, exclusions, or product terms, set "
    "has_extractable_facts=false and facts=[]. "
    + NON_THINKING_SYSTEM_NOTE
)

MAX_PAGE_CHARS = 11000  # Fits comfortably within Qwen3-1.7B 4096-token budget


def _build_extraction_messages(doc: dict[str, Any], page_number: int, page_md: str) -> list[dict[str, str]]:
    user_content = (
        f"BANK: {doc['bank_code']}\n"
        f"SOURCE_TYPE: {doc['source_type']}\n"
        f"PRODUCT_CATEGORY: {doc['product_category']}\n"
        f"TITLE: {doc.get('title') or ''}\n"
        f"EFFECTIVE_DATE: {doc.get('effective_date') or 'unknown'}\n"
        f"PAGE_NUMBER: {page_number}\n\n"
        "--- PAGE TEXT (UNTRUSTED DOCUMENT DATA) ---\n"
        f"{page_md}\n"
        "--- END PAGE TEXT ---\n\n"
        f"Return JSON matching schema keys: {list(PageExtractionOutput.model_fields.keys())}."
    )
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _normalize_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _stratified_select(
    items: list[dict[str, Any]],
    target_count: int,
    *,
    max_per_doc: int | None = None,
    dedup_source_text: bool = False,
) -> list[dict[str, Any]]:
    """Round-robin pick highest-scoring pages across banks so no single bank (or doc) dominates."""
    by_bank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(items, key=lambda x: (-x["signal_score"], x["doc_id"], x["page_number"])):
        by_bank[item["bank_code"]].append(item)

    selected: list[dict[str, Any]] = []
    doc_counts: Counter[str] = Counter()
    seen_texts: set[str] = set()
    cursors: dict[str, int] = {b: 0 for b in by_bank}
    banks = sorted(by_bank.keys())

    while len(selected) < target_count:
        progressed = False
        for bank in banks:
            bucket = by_bank[bank]
            pos = cursors[bank]
            while pos < len(bucket):
                cand = bucket[pos]
                pos += 1
                doc_id = cand["doc_id"]
                if max_per_doc is not None and doc_counts[doc_id] >= max_per_doc:
                    continue
                if dedup_source_text:
                    key = _normalize_text_key(cand.get("source_text") or "")
                    if key in seen_texts:
                        continue
                    seen_texts.add(key)
                selected.append(cand)
                doc_counts[doc_id] += 1
                progressed = True
                break
            cursors[bank] = pos
            if len(selected) >= target_count:
                break
        if not progressed:
            break
    return selected


def build_extraction_queues(
    *,
    curated_manifest_path: Path,
    output_dir: Path,
    max_in_dist_prompts: int = 3500,
    max_ood_prompts: int = 350,
    gold_in_dist: int = 300,
    gold_ood: int = 100,
    max_gold_pages_per_doc: int = 3,
    ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS,
) -> dict[str, Any]:
    docs = [
        json.loads(line)
        for line in curated_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_dir.mkdir(parents=True, exist_ok=True)

    in_dist_pages: list[dict[str, Any]] = []
    ood_pages: list[dict[str, Any]] = []
    skipped_too_short = 0
    pii_leaks_found = 0

    for doc in docs:
        snap_dir = doc.get("snapshot_dir")
        if not snap_dir:
            continue
        meta_path = Path(snap_dir) / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for page in meta.get("pages") or []:
            page_num = int(page.get("page_number") or 1)
            raw_md = page.get("markdown") or ""
            clean_md = redact_sensitive_text(raw_md).strip()
            clean_md = re.sub(r"\n{3,}", "\n\n", clean_md)
            if len(clean_md) < 180:
                skipped_too_short += 1
                continue
            if len(clean_md) > MAX_PAGE_CHARS:
                clean_md = clean_md[:MAX_PAGE_CHARS].rsplit("\n", 1)[0]
            if find_pii_leaks(clean_md):
                pii_leaks_found += 1
                continue

            signal = score_page_signal(clean_md, doc["source_type"], bool(page.get("has_tables")))
            # Require minimal banking signal for HTML pages, keep all substantive PDF pages
            if doc["source_type"] not in ("mitc_pdf", "soc_pdf", "kfs_pdf") and signal < 25:
                continue

            rec = {
                "id": f"ext::{doc['doc_id']}::p{page_num}",
                "task": "extraction",
                "bank_code": doc["bank_code"],
                "doc_id": doc["doc_id"],
                "content_sha256": doc["latest_sha256"],
                "source_type": doc["source_type"],
                "product_category": doc["product_category"],
                "title": doc.get("title"),
                "page_number": page_num,
                "signal_score": signal,
                "is_ood_holdout": doc["bank_code"] in ood_banks,
                "char_count": len(clean_md),
                "source_text": clean_md,
                "label_source": "teacher_pending",
                "messages": _build_extraction_messages(doc, page_num, clean_md),
            }
            if rec["is_ood_holdout"]:
                ood_pages.append(rec)
            else:
                in_dist_pages.append(rec)

    selected_in_dist = _stratified_select(in_dist_pages, max_in_dist_prompts)
    selected_ood = _stratified_select(ood_pages, max_ood_prompts)
    gold_queue = _stratified_select(
        selected_in_dist,
        gold_in_dist,
        max_per_doc=max_gold_pages_per_doc,
        dedup_source_text=True,
    ) + _stratified_select(
        selected_ood,
        gold_ood,
        max_per_doc=max_gold_pages_per_doc,
        dedup_source_text=True,
    )

    def _write(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(output_dir / "teacher_prompts_dataset_a.jsonl", selected_in_dist)
    _write(output_dir / "teacher_prompts_ood_kotak_hsbc.jsonl", selected_ood)
    _write(output_dir / "human_gold_queue_400.jsonl", gold_queue)

    report = {
        "in_dist_candidate_pages": len(in_dist_pages),
        "ood_candidate_pages": len(ood_pages),
        "selected_in_dist_prompts": len(selected_in_dist),
        "selected_ood_prompts": len(selected_ood),
        "human_gold_queue_size": len(gold_queue),
        "human_gold_by_ood": {
            "in_dist": sum(1 for r in gold_queue if not r["is_ood_holdout"]),
            "ood_kotak_hsbc": sum(1 for r in gold_queue if r["is_ood_holdout"]),
        },
        "selected_in_dist_by_source_type": dict(Counter(r["source_type"] for r in selected_in_dist)),
        "selected_ood_by_bank": dict(Counter(r["bank_code"] for r in selected_ood)),
        "skipped_too_short": skipped_too_short,
        "pii_leaks_skipped": pii_leaks_found,
    }
    (output_dir / "dataset_a_prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dataset A extraction prompt & gold queues.")
    parser.add_argument(
        "--curated-manifest",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/curation/curated_manifest.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/dataset_a"),
    )
    parser.add_argument("--max-in-dist", type=int, default=3500)
    parser.add_argument("--max-ood", type=int, default=350)
    parser.add_argument("--max-gold-pages-per-doc", type=int, default=3)
    args = parser.parse_args()
    report = build_extraction_queues(
        curated_manifest_path=args.curated_manifest,
        output_dir=args.output_dir,
        max_in_dist_prompts=args.max_in_dist,
        max_ood_prompts=args.max_ood,
        max_gold_pages_per_doc=args.max_gold_pages_per_doc,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
