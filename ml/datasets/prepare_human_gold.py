"""Sync, deduplicate, separate eval vs. audit slices, and prioritize human_gold_queue_400.jsonl.

Does NOT modify any training/val/test JSONL splits. Reads existing Dataset A outputs under
`ml/work/dataset_a/` and writes:
  - human_gold_queue_400.jsonl             (in-place system prompt sync only; preserves all 400 rows)
  - gold_review/gold_eval_ood_kotak_hsbc.jsonl   (deduped OOD eval queue — pure held-out)
  - gold_review/gold_eval_in_dist_unseen.jsonl    (in-dist rows with ZERO id/sha256 train exposure)
  - gold_review/gold_audit_train_exposed.jsonl   (doc-exposed rows — teacher audit only, NOT eval!)
  - gold_review/human_gold_review_index.csv      (compact triage sheet sorted by ROI priority)
  - gold_review/human_gold_review_summary.json   (counts, dedup log, prompt-sync & leakage checks)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ml.datasets.build_extraction import EXTRACTION_SYSTEM_PROMPT
from ml.datasets.teacher_bootstrap import clean_teacher_json_text
from ml.schemas import OOD_HOLDOUT_BANKS

_SOURCE_AUTHORITY_RANK = {
    "kfs_pdf": 6,
    "soc_pdf": 5,
    "mitc_pdf": 4,
    "official_terms_html": 3,
    "product_html": 2,
    "discovery_html": 1,
}

_HARD_BANKS = {"INDUSIND", "BOB", "IDFCFIRST", "KOTAK", "AXIS", "RBL"}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _norm_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _error_categories(errors: list[str]) -> list[str]:
    cats: set[str] = set()
    for err in errors:
        es = str(err)
        if "excerpt_not_in_page" in es:
            cats.add("excerpt_not_in_page")
        elif "value_numbers_not_in_excerpt" in es:
            cats.add("value_numbers_not_in_excerpt")
        elif es.startswith("schema_error"):
            cats.add("schema_error")
        else:
            cats.add(es.split(":", 1)[0])
    return sorted(cats)


def _score_review_priority(
    *,
    is_rejected: bool,
    error_cats: list[str],
    bank_code: str,
    source_type: str,
    is_ood: bool,
    signal_score: int,
    char_count: int,
) -> tuple[str, int]:
    """Return (priority_tier, numeric_priority_score), higher = review first."""
    score = 0
    if is_rejected:
        score += 100
        if error_cats == ["excerpt_not_in_page"]:
            score += 40
            tier = "P1"
        elif "schema_error" in error_cats:
            score += 30
            tier = "P1"
        elif "excerpt_not_in_page" in error_cats:
            score += 20
            tier = "P1"
        else:
            score += 10
            tier = "P2"
    else:
        tier = "P3"

    if is_ood:
        score += 15
    if source_type == "soc_pdf":
        score += 20
    elif source_type in ("kfs_pdf", "mitc_pdf"):
        score += 12
    elif source_type == "official_terms_html":
        score += 8
    if bank_code in _HARD_BANKS:
        score += 10
    if signal_score >= 100:
        score += 8
    elif signal_score >= 80:
        score += 4
    if char_count >= 8000:
        score += 5
    return tier, score


def _pick_preferred_dup_index(rows: list[dict[str, Any]], indices: list[int]) -> int:
    def _rank(i: int) -> tuple[int, int, int, int]:
        r = rows[i]
        title = (r.get("title") or "").lower()
        fee_title = 1 if ("fees" in title or "charges" in title or "schedule" in title or "mitc" in title) else 0
        auth = _SOURCE_AUTHORITY_RANK.get(r.get("source_type") or "", 0)
        sig = int(r.get("signal_score") or 0)
        return (fee_title, auth, sig, -i)

    return max(indices, key=_rank)


def prepare_human_gold_review(
    *,
    dataset_a_dir: Path,
    output_dir: Path | None = None,
    ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS,
    sync_source_queue: bool = True,
) -> dict[str, Any]:
    gold_path = dataset_a_dir / "human_gold_queue_400.jsonl"
    out_dir = output_dir or (dataset_a_dir / "gold_review")
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_rows = _load_jsonl(gold_path)
    if not gold_rows:
        raise FileNotFoundError(f"Empty or missing gold queue: {gold_path}")

    # Load teacher runs and split memberships (read-only)
    raw_teacher: dict[str, dict[str, Any]] = {}
    for fname in ("raw_teacher_a.jsonl", "raw_teacher_a_ood.jsonl"):
        for r in _load_jsonl(dataset_a_dir / fname):
            raw_teacher[r["id"]] = r

    rejected: dict[str, list[str]] = {}
    for fname in ("rejected_a.jsonl", "rejected_a_ood.jsonl"):
        for r in _load_jsonl(dataset_a_dir / fname):
            rejected[r["id"]] = [str(e) for e in (r.get("errors") or [])]

    train_rows = _load_jsonl(dataset_a_dir / "accepted_train.jsonl")
    val_rows = _load_jsonl(dataset_a_dir / "accepted_val.jsonl")
    test_rows = _load_jsonl(dataset_a_dir / "accepted_test.jsonl")
    ood_acc_rows = _load_jsonl(dataset_a_dir / "accepted_ood.jsonl")

    train_ids = {r["id"] for r in train_rows}
    train_shas = {r.get("content_sha256") for r in train_rows if r.get("content_sha256")}
    val_ids = {r["id"] for r in val_rows}
    test_ids = {r["id"] for r in test_rows}
    ood_acc_ids = {r["id"] for r in ood_acc_rows}

    # Safety check: zero OOD leakage in training split
    leaked_ood_train = [r["id"] for r in train_rows if r.get("bank_code") in ood_banks]
    if leaked_ood_train:
        raise RuntimeError(f"OOD bank leakage detected in accepted_train.jsonl: {leaked_ood_train[:5]}")

    # 1. Sync system prompt to canonical EXTRACTION_SYSTEM_PROMPT
    prompts_updated = 0
    for r in gold_rows:
        msgs = r.get("messages") or []
        if msgs and msgs[0].get("role") == "system" and msgs[0].get("content") != EXTRACTION_SYSTEM_PROMPT:
            msgs[0]["content"] = EXTRACTION_SYSTEM_PROMPT
            prompts_updated += 1
    if sync_source_queue and prompts_updated > 0:
        _write_jsonl_atomic(gold_path, gold_rows)

    # 2. Identify exact normalized source_text duplicates (for clean eval slices)
    by_text: dict[str, list[int]] = {}
    for idx, r in enumerate(gold_rows):
        key = _norm_text_key(r.get("source_text") or "")
        by_text.setdefault(key, []).append(idx)

    dropped_dup_indices: set[int] = set()
    dedup_log: list[dict[str, str]] = []
    for idxs in by_text.values():
        if len(idxs) > 1:
            keep_idx = _pick_preferred_dup_index(gold_rows, idxs)
            keep_id = gold_rows[keep_idx]["id"]
            for i in idxs:
                if i != keep_idx:
                    dropped_dup_indices.add(i)
                    dedup_log.append(
                        {
                            "dropped_id": gold_rows[i]["id"],
                            "dropped_title": gold_rows[i].get("title") or "",
                            "kept_id": keep_id,
                            "kept_title": gold_rows[keep_idx].get("title") or "",
                            "bank_code": gold_rows[i].get("bank_code") or "",
                        }
                    )

    # 3. Enrich, classify into non-overlapping slices, and sort by ROI priority
    eval_ood: list[dict[str, Any]] = []
    eval_in_dist: list[dict[str, Any]] = []
    audit_train_exposed: list[dict[str, Any]] = []

    for idx, r in enumerate(gold_rows):
        if idx in dropped_dup_indices:
            continue

        rid = r["id"]
        is_ood = bool(r.get("is_ood_holdout")) or r.get("bank_code") in ood_banks
        in_train_id = rid in train_ids
        in_train_sha = bool(r.get("content_sha256")) and r.get("content_sha256") in train_shas

        if is_ood:
            review_slice = "eval_ood_kotak_hsbc"
            if rid in ood_acc_ids:
                exposure_status = "ood_accepted_test"
                teacher_status = "accepted"
            elif rid in rejected:
                exposure_status = "ood_rejected"
                teacher_status = "rejected"
            else:
                exposure_status = "ood_pending"
                teacher_status = "pending"
        elif in_train_id or in_train_sha:
            review_slice = "audit_train_exposed"
            exposure_status = "train_exact_id" if in_train_id else "train_same_sha256"
            if in_train_id:
                teacher_status = "accepted"
            elif rid in rejected:
                teacher_status = "rejected"
            elif rid in val_ids:
                teacher_status = "accepted_val_doc_overlap"
            elif rid in test_ids:
                teacher_status = "accepted_test_doc_overlap"
            else:
                teacher_status = "pending"
        else:
            review_slice = "eval_in_dist_unseen"
            if rid in val_ids:
                exposure_status = "unseen_val"
                teacher_status = "accepted"
            elif rid in test_ids:
                exposure_status = "unseen_test_in_dist"
                teacher_status = "accepted"
            elif rid in rejected:
                exposure_status = "unseen_rejected"
                teacher_status = "rejected"
            else:
                exposure_status = "unseen_pending"
                teacher_status = "pending"

        errs = rejected.get(rid, [])
        err_cats = _error_categories(errs)
        raw_rec = raw_teacher.get(rid)
        teacher_draft_raw = raw_rec.get("teacher_output") if raw_rec else None
        teacher_draft_parsed: dict[str, Any] | None = None
        if isinstance(teacher_draft_raw, str) and teacher_draft_raw.strip():
            cleaned = clean_teacher_json_text(teacher_draft_raw)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    teacher_draft_parsed = parsed
            except json.JSONDecodeError:
                teacher_draft_parsed = None

        priority_tier, priority_score = _score_review_priority(
            is_rejected=(teacher_status == "rejected"),
            error_cats=err_cats,
            bank_code=r.get("bank_code") or "",
            source_type=r.get("source_type") or "",
            is_ood=is_ood,
            signal_score=int(r.get("signal_score") or 0),
            char_count=int(r.get("char_count") or 0),
        )

        enriched = dict(r)
        enriched.update(
            {
                "review_slice": review_slice,
                "eligible_for_heldout_eval": review_slice != "audit_train_exposed",
                "exposure_status": exposure_status,
                "teacher_status": teacher_status,
                "teacher_model": raw_rec.get("teacher_model") if raw_rec else None,
                "teacher_error_count": len(errs),
                "teacher_error_categories": err_cats,
                "teacher_errors": errs,
                "teacher_draft_parsed": teacher_draft_parsed,
                "teacher_draft_raw": None if teacher_draft_parsed is not None else teacher_draft_raw,
                "priority_tier": priority_tier,
                "priority_score": priority_score,
                "review_status": "pending",
                "human_gold_output": None,
                "reviewer_notes": "",
            }
        )

        if review_slice == "eval_ood_kotak_hsbc":
            eval_ood.append(enriched)
        elif review_slice == "eval_in_dist_unseen":
            eval_in_dist.append(enriched)
        else:
            audit_train_exposed.append(enriched)

    # Hard leakage invariants
    for rec in eval_ood + eval_in_dist:
        assert rec["id"] not in train_ids, f"Train ID leaked into eval: {rec['id']}"
        assert rec["content_sha256"] not in train_shas, f"Train SHA leaked into eval: {rec['id']}"

    def _sort_key(rec: dict[str, Any]) -> tuple[int, int, str, str]:
        return (-rec["priority_score"], -int(rec.get("signal_score") or 0), rec["bank_code"], rec["id"])

    eval_ood.sort(key=_sort_key)
    eval_in_dist.sort(key=_sort_key)
    audit_train_exposed.sort(key=_sort_key)

    _write_jsonl_atomic(out_dir / "gold_eval_ood_kotak_hsbc.jsonl", eval_ood)
    _write_jsonl_atomic(out_dir / "gold_eval_in_dist_unseen.jsonl", eval_in_dist)
    _write_jsonl_atomic(out_dir / "gold_audit_train_exposed.jsonl", audit_train_exposed)

    # Write compact CSV triage sheet sorted by ROI priority (eval slices first on tie)
    all_rows = eval_ood + eval_in_dist + audit_train_exposed
    slice_rank = {"eval_ood_kotak_hsbc": 0, "eval_in_dist_unseen": 1, "audit_train_exposed": 2}
    all_rows.sort(key=lambda rec: (-rec["priority_score"], slice_rank[rec["review_slice"]], rec["bank_code"], rec["id"]))

    csv_path = out_dir / "human_gold_review_index.csv"
    fieldnames = [
        "priority_tier",
        "priority_score",
        "review_slice",
        "eligible_for_heldout_eval",
        "bank_code",
        "source_type",
        "product_category",
        "teacher_status",
        "teacher_error_categories",
        "teacher_error_count",
        "exposure_status",
        "signal_score",
        "char_count",
        "page_number",
        "doc_id",
        "id",
        "title",
        "review_status",
        "reviewer_notes",
    ]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in all_rows:
            writer.writerow(
                {
                    **{k: rec.get(k, "") for k in fieldnames},
                    "teacher_error_categories": ";".join(rec["teacher_error_categories"]),
                }
            )
    tmp_csv.replace(csv_path)

    def _slice_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "unique_docs": len({r["doc_id"] for r in rows}),
            "by_priority_tier": dict(sorted(Counter(r["priority_tier"] for r in rows).items())),
            "by_teacher_status": dict(Counter(r["teacher_status"] for r in rows)),
            "by_exposure_status": dict(Counter(r["exposure_status"] for r in rows)),
            "by_source_type": dict(Counter(r["source_type"] for r in rows)),
        }

    summary = {
        "input_queue_rows": len(gold_rows),
        "system_prompts_synced": prompts_updated,
        "system_prompt_len_chars": len(EXTRACTION_SYSTEM_PROMPT),
        "duplicates_dropped": len(dedup_log),
        "dedup_log": dedup_log,
        "total_review_rows": len(all_rows),
        "eligible_for_heldout_eval_total": len(eval_ood) + len(eval_in_dist),
        "excluded_train_exposed_total": len(audit_train_exposed),
        "train_leakage_in_eval_slices": 0,
        "slices": {
            "eval_ood_kotak_hsbc": _slice_stats(eval_ood),
            "eval_in_dist_unseen": _slice_stats(eval_in_dist),
            "audit_train_exposed": _slice_stats(audit_train_exposed),
        },
        "priority_totals": dict(sorted(Counter(r["priority_tier"] for r in all_rows).items())),
    }
    (out_dir / "human_gold_review_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync system prompt, dedup, separate eval vs. audit, and prioritize human gold queue."
    )
    parser.add_argument(
        "--dataset-a-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/dataset_a"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--no-sync-source", action="store_true")
    args = parser.parse_args()
    summary = prepare_human_gold_review(
        dataset_a_dir=args.dataset_a_dir,
        output_dir=args.output_dir,
        sync_source_queue=not args.no_sync_source,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
