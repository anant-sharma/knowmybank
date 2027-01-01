"""Stage 0 corpus curator: filter extracted-data/ snapshots into clean retail banking data.

Reads manifest.sqlite3 + content-addressed snapshots (read-only), translates container
paths (/data/snapshots/...) to host paths, excludes non-essential/regional/duplicate/stale/
empty/stub docs, preserves retail allowlist exceptions (e.g., IndusInd corporate-path
savings-account SOC PDFs), re-redacts PII across every page, and writes:
  - curated_manifest.jsonl    (retained docs + drop-free metadata)
  - dropped_report.jsonl      (every excluded doc + exact reason)
  - abstention_pool.jsonl     (missing/blocked/stub bank records for Dataset D & evals)
  - curation_report.json      (summary statistics & PII audit)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from ml.privacy import find_pii_leaks, redact_sensitive_text
from ml.schemas import OOD_HOLDOUT_BANKS

ALLOWLIST_URL_SUBSTRINGS = (
    "indusind-corporate/schedule-of-charges/savings-account",
)

REGIONAL_PATTERNS = re.compile(
    r"(?:/|-|_)(?:konkani|garo|mizo|panar|bodo|hindi|marathi|gujarati|tamil|telugu|"
    r"kannada|malayalam|bengali|punjabi|odia|oriya|assamese|urdu|khasi|nepali|manipuri|"
    r"sanskrit|dogri|maithili|santali|sindhi|kashmiri)(?:/|-|_|\.)",
    re.IGNORECASE,
)

NON_ESSENTIAL_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("blog_or_promo", re.compile(r"/banking-blogs/|/blogs?/|/articles?/|/offers?/|/promotions?/", re.I)),
    (
        "governance_or_aml",
        re.compile(
            r"wolfsberg|anti-money-laundering|aml-questionnaire|correspondent-accounts|"
            r"terminated-vendors|list-of-dsa|cbg-list|wheels-list|board-note|"
            r"investor-grievance|depository-services|resolution-framework|smairac|"
            r"npci-insurance-annexure|openingform|opening-form|requisition-form|aof-for-|"
            r"tabsme|casa-byod",
            re.I,
        ),
    ),
    (
        "stale_2016",
        re.compile(r"elite-terms-and-conditions-2016\.pdf", re.I),
    ),
    (
        "gift_city_or_fx_policy",
        re.compile(
            r"gift[\s_-]?city|ifsc[\s_-]?banking|ibu[\s_-]|fx[\s_-]?policy|treasury[\s_-]|"
            r"correspondent[\s_-]bank|fem[a\s_-]|external[\s_-]commercial",
            re.I,
        ),
    ),
    (
        "corporate_merchant_current",
        re.compile(
            r"current[\s_-]account|merchant|pos[\s_-]terminal|qr[\s_-]code|payment[\s_-]gateway|"
            r"corporate[\s_-]banking|corporate[\s_-]account|business[\s_-]banking|wholesale|"
            r"msme|commercial[\s_-]card|corporate[\s_-]card|salary-corporate|trade[\s_-]finance|"
            r"cms[\s_-]|escrow|overdraft-business",
            re.I,
        ),
    ),
    (
        "nri_account",
        re.compile(r"(?:/|-|_)(?:nre|nro|fcnr|rfc)(?:/|-|_|\.)|nri[\s_-]banking|/nri/", re.I),
    ),
    (
        "forex_or_prepaid",
        re.compile(
            r"forex[\s_-]card|travel[\s_-]card|multi[\s_-]?currency[\s_-]card|prepaid[\s_-]card|"
            r"gift[\s_-]card|remittance|outward-remit|inward-remit|foreign-exchange-card",
            re.I,
        ),
    ),
    (
        "fastag_wallet_mf_insurance",
        re.compile(
            r"fastag|wallet|mutual[\s_-]fund|insurance|demat|trading[\s_-]account|"
            r"nps\b|ppf\b|apy\b|sovereign[\s_-]gold|ulip|bancassurance|pmjjby|pmsby",
            re.I,
        ),
    ),
    (
        "phase2_loan",
        re.compile(
            r"/loans?/|home[\s_-]loan|personal[\s_-]loan|car[\s_-]loan|auto[\s_-]loan|"
            r"education[\s_-]loan|gold[\s_-]loan|business[\s_-]loan|loan-against|"
            r"lap[\s_-]|kisan[\s_-]credit|agriculture[\s_-]loan",
            re.I,
        ),
    ),
]

RETAIL_GENERAL_SIGNAL = re.compile(
    r"mitc|most[\s_-]important|schedule[\s_-]of[\s_-]charges|\bsoc\b|service[\s_-]charges|"
    r"fees?[\s_-]and[\s_-]charges|kfs|key[\s_-]fact|tariff|annual[\s_-]fee|joining[\s_-]fee|"
    r"credit[\s_-]card|debit[\s_-]card|savings?[\s_-]account|minimum[\s_-]balance|"
    r"\bmab\b|\bamb\b|lounge|reward|cashback|forex[\s_-]markup|atm[\s_-]charge|"
    r"cheque[\s_-]return|late[\s_-]payment|fuel[\s_-]surcharge|interest[\s_-]rate|"
    r"terms[\s_-]and[\s_-]conditions|cardmember",
    re.I,
)

HIGH_SIGNAL_FACT_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*\d|\d+(?:\.\d+)?\s*%|\bgst\b|\bmab\b|\bamb\b|\bfee\b|\bcharge\b|\blounge\b|\bwaiver\b",
    re.I,
)

STUB_CHAR_THRESHOLD = 200


def resolve_host_snapshot_dir(raw_snapshot_path: str | None, extracted_data_dir: Path) -> Path | None:
    """Translate container path (/data/snapshots/...) to host extracted-data/snapshots/... path."""
    if not raw_snapshot_path:
        return None
    p = Path(raw_snapshot_path)
    if p.exists():
        return p
    marker = "/snapshots/"
    if marker in raw_snapshot_path:
        rel = raw_snapshot_path.split(marker, 1)[1]
        candidate = extracted_data_dir / "snapshots" / rel
        if candidate.exists():
            return candidate
    return None


def classify_document(row: dict[str, Any], title: str | None = None, parsed_md: str = "") -> tuple[bool, str]:
    """Return (keep, reason) for a manifest document row."""
    status = row.get("crawl_status", "")
    url = (row.get("source_url") or "").lower()
    category = (row.get("product_category") or "").lower()
    vectors = int(row.get("vectors_upserted") or 0)
    pages = int(row.get("pages_parsed") or 0)
    title_l = (title or "").lower()
    combined = f"{url} {title_l}"

    if status not in ("fetched", "unchanged"):
        return False, f"crawl_status:{status}"
    if pages <= 0 or vectors <= 0:
        return False, "zero_pages_or_vectors"

    # Empty or known broken SBI pages
    stripped_len = len(re.sub(r"<!--\s*\[Page\s+\d+\]\s*-->|---", "", parsed_md).strip())
    if stripped_len == 0:
        return False, "empty_parsed_md"
    if stripped_len < STUB_CHAR_THRESHOLD:
        return False, "stub_short_page"

    # Explicit regional language check FIRST (even if allowlisted retail path)
    if REGIONAL_PATTERNS.search(url):
        return False, "regional_language"

    # Explicit retail allowlist exception (e.g., IndusInd corporate-path savings SOC PDFs)
    if any(sub in url for sub in ALLOWLIST_URL_SUBSTRINGS):
        return True, "allowlist_retail_soc"

    # Drop Phase 2 loans by category or URL
    if category == "loan":
        return False, "phase2_loan_category"

    for rule_name, pattern in NON_ESSENTIAL_RULES:
        # Match URL for PDFs/credit-card docs because bank CMS PDFs often embed stale copy-pasted <Title> metadata
        # (e.g., Axis Atlas & Airtel Axis PDFs carry 'MAB CA Synergy Merchant Cashback Offer' in PDF metadata).
        target = url if (row.get("source_type", "").endswith("_pdf") or category == "credit_card") else combined
        if pattern.search(target):
            return False, rule_name

    # For `general` category docs, require clear retail fee/product/terms signal
    if category == "general":
        sample_text = f"{combined} {parsed_md[:2000]}"
        if not RETAIL_GENERAL_SIGNAL.search(sample_text):
            return False, "general_low_signal"

    return True, "kept_retail"


def _canonical_dedup_key(bank_code: str, source_url: str, content_sha256: str | None) -> tuple[str, str]:
    """Build secondary duplicate key to collapse mirror URLs (e.g. UCO web/guest/service-charges)."""
    norm_url = source_url.lower().split("?")[0].split("#")[0].rstrip("/")
    norm_url = norm_url.replace("/web/guest/", "/")
    if content_sha256:
        return (bank_code.upper(), norm_url)
    return (bank_code.upper(), norm_url)


def score_page_signal(markdown: str, source_type: str, has_tables: bool) -> int:
    """Heuristic score to prioritize high-value fee/terms pages for Dataset A & gold labeling."""
    score = 0
    if source_type in ("mitc_pdf", "soc_pdf", "kfs_pdf"):
        score += 40
    elif source_type == "official_terms_html":
        score += 20
    elif source_type == "product_html":
        score += 15
    if has_tables or ("|" in markdown and markdown.count("|") >= 6):
        score += 30
    hits = len(HIGH_SIGNAL_FACT_RE.findall(markdown))
    score += min(hits * 3, 30)
    if 300 <= len(markdown) <= 10000:
        score += 10
    return score


def curate_corpus(
    *,
    extracted_data_dir: Path,
    output_dir: Path,
    ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS,
) -> dict[str, Any]:
    manifest_db = extracted_data_dir / "manifest.sqlite3"
    if not manifest_db.exists():
        raise FileNotFoundError(f"Manifest DB not found: {manifest_db}")

    output_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{manifest_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM documents ORDER BY bank_code, source_type, doc_id")]
    conn.close()

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    abstention_pool: list[dict[str, Any]] = []

    seen_sha: set[str] = set()
    seen_canonical_url: dict[tuple[str, str], str] = {}
    drop_reasons: Counter[str] = Counter()
    kept_by_bank: Counter[str] = Counter()
    kept_by_cat: Counter[str] = Counter()
    kept_by_src: Counter[str] = Counter()
    pii_redactions_total = 0
    pii_leaks_after = 0
    total_kept_vectors = 0
    total_kept_pages = 0

    for row in rows:
        bank = (row.get("bank_code") or "").upper()
        doc_id = row["doc_id"]
        status = row.get("crawl_status", "")
        snap_dir = resolve_host_snapshot_dir(row.get("snapshot_path"), extracted_data_dir)
        title = None
        parsed_md = ""
        meta: dict[str, Any] = {}

        if snap_dir is not None:
            meta_file = snap_dir / "metadata.json"
            md_file = snap_dir / "parsed.md"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                title = meta.get("title")
            if md_file.exists():
                parsed_md = md_file.read_text(encoding="utf-8", errors="ignore")

        keep, reason = classify_document(row, title=title, parsed_md=parsed_md)

        if not keep:
            drop_reasons[reason] += 1
            dropped.append(
                {
                    "doc_id": doc_id,
                    "bank_code": bank,
                    "source_url": row.get("source_url"),
                    "source_type": row.get("source_type"),
                    "product_category": row.get("product_category"),
                    "vectors_upserted": int(row.get("vectors_upserted") or 0),
                    "reason": reason,
                }
            )
            if reason in ("crawl_status:robots_disallowed", "crawl_status:blocked_manual_required", "stub_short_page"):
                abstention_pool.append(
                    {
                        "doc_id": doc_id,
                        "bank_code": bank,
                        "source_url": row.get("source_url"),
                        "product_category": row.get("product_category"),
                        "reason": reason,
                    }
                )
            continue

        sha = row.get("latest_sha256") or ""
        if sha and sha in seen_sha:
            drop_reasons["duplicate_sha256"] += 1
            dropped.append(
                {
                    "doc_id": doc_id,
                    "bank_code": bank,
                    "source_url": row.get("source_url"),
                    "source_type": row.get("source_type"),
                    "product_category": row.get("product_category"),
                    "vectors_upserted": int(row.get("vectors_upserted") or 0),
                    "reason": "duplicate_sha256",
                }
            )
            continue

        dedup_key = _canonical_dedup_key(bank, row.get("source_url") or "", sha)
        if dedup_key in seen_canonical_url:
            drop_reasons["duplicate_canonical_url"] += 1
            dropped.append(
                {
                    "doc_id": doc_id,
                    "bank_code": bank,
                    "source_url": row.get("source_url"),
                    "source_type": row.get("source_type"),
                    "product_category": row.get("product_category"),
                    "vectors_upserted": int(row.get("vectors_upserted") or 0),
                    "reason": f"duplicate_canonical_url:{seen_canonical_url[dedup_key]}",
                }
            )
            continue

        if sha:
            seen_sha.add(sha)
        seen_canonical_url[dedup_key] = doc_id

        # Re-redact PII at page level and verify zero leaks
        if parsed_md:
            redacted = redact_sensitive_text(parsed_md)
            if redacted != parsed_md:
                pii_redactions_total += 1
            if find_pii_leaks(redacted):
                pii_leaks_after += 1

        pages_meta = meta.get("pages") or []
        best_page_score = max(
            (
                score_page_signal(
                    redact_sensitive_text(p.get("markdown") or ""),
                    row.get("source_type") or "",
                    bool(p.get("has_tables")),
                )
                for p in pages_meta
            ),
            default=0,
        )

        record = {
            "doc_id": doc_id,
            "bank_code": bank,
            "source_url": row.get("source_url"),
            "source_type": row.get("source_type"),
            "product_category": row.get("product_category"),
            "product_hint": meta.get("product_hint"),
            "title": title,
            "authority_score": meta.get("authority_score"),
            "effective_date": row.get("effective_date") or meta.get("effective_date"),
            "latest_sha256": sha,
            "sha12": sha[:12] if sha else "",
            "pages_parsed": int(row.get("pages_parsed") or 0),
            "vectors_upserted": int(row.get("vectors_upserted") or 0),
            "snapshot_dir": str(snap_dir) if snap_dir else None,
            "keep_reason": reason,
            "best_page_score": best_page_score,
            "is_ood_holdout": bank in ood_banks,
        }
        kept.append(record)
        kept_by_bank[bank] += 1
        kept_by_cat[row.get("product_category") or "unknown"] += 1
        kept_by_src[row.get("source_type") or "unknown"] += 1
        total_kept_vectors += record["vectors_upserted"]
        total_kept_pages += record["pages_parsed"]

    # Persist outputs
    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    curated_path = output_dir / "curated_manifest.jsonl"
    dropped_path = output_dir / "dropped_report.jsonl"
    abstention_path = output_dir / "abstention_pool.jsonl"
    report_path = output_dir / "curation_report.json"

    _write_jsonl(curated_path, kept)
    _write_jsonl(dropped_path, dropped)
    _write_jsonl(abstention_path, abstention_pool)

    report = {
        "extracted_data_dir": str(extracted_data_dir),
        "total_manifest_docs": len(rows),
        "kept_docs": len(kept),
        "dropped_docs": len(dropped),
        "abstention_pool_docs": len(abstention_pool),
        "kept_vectors_expected": total_kept_vectors,
        "kept_pages_total": total_kept_pages,
        "ood_holdout_banks": list(ood_banks),
        "ood_holdout_docs": sum(1 for r in kept if r["is_ood_holdout"]),
        "ood_holdout_vectors": sum(r["vectors_upserted"] for r in kept if r["is_ood_holdout"]),
        "pii_docs_redacted_on_parsed_md": pii_redactions_total,
        "pii_leaks_remaining_after_redaction": pii_leaks_after,
        "kept_by_bank": dict(kept_by_bank.most_common()),
        "kept_by_category": dict(kept_by_cat.most_common()),
        "kept_by_source_type": dict(kept_by_src.most_common()),
        "drop_reasons": dict(drop_reasons.most_common()),
        "curated_manifest_sha256": hashlib.sha256(curated_path.read_bytes()).hexdigest(),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate KnowMyBank extracted-data/ for Stage 2 ML.")
    parser.add_argument(
        "--extracted-data-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/extracted-data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/curation"),
    )
    args = parser.parse_args()
    report = curate_corpus(
        extracted_data_dir=args.extracted_data_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
