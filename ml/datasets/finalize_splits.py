"""Split verified teacher-drafted Datasets A and D with strict group & OOD hygiene.

Also normalizes Dataset D status labels where Nemotron emitted `conflict_resolved`
with `authority_note=null` on ordinary single-answer or unanswerable contexts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.datasets.split import assert_no_ood_leakage, assign_group_split, save_splits
from ml.datasets.teacher_bootstrap import read_jsonl
from ml.schemas import OOD_HOLDOUT_BANKS

_CONFLICT_TERMS = (
    "conflict",
    "discrep",
    "precedence",
    "supersede",
    "differs",
    "higher authority",
)
_ABSTAIN_PHRASES = (
    "cannot be determined",
    "not stated in the provided",
    "do not contain information",
    "lacks a consolidated",
)


def normalize_synthesis_record(rec: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Normalize teacher `status` field without altering quotes or numeric facts."""
    msgs = list(rec.get("messages") or [])
    if not msgs or msgs[-1].get("role") != "assistant":
        return rec, "unchanged"
    payload = json.loads(msgs[-1]["content"])
    status = payload.get("status")
    if status != "conflict_resolved":
        return rec, "unchanged"

    has_note = bool((payload.get("authority_note") or "").strip())
    ans_lower = (payload.get("answer") or "").lower()
    is_abstain = any(p in ans_lower for p in _ABSTAIN_PHRASES)
    has_conflict_word = any(w in ans_lower for w in _CONFLICT_TERMS)

    tag = "kept_conflict"
    if has_note:
        tag = "kept_conflict"
    elif is_abstain:
        payload["status"] = "abstained"
        payload["citations"] = []
        if not payload.get("abstain_reason"):
            payload["abstain_reason"] = (payload.get("answer") or "Insufficient context.")[:240]
        tag = "conflict_to_abstained"
    elif not has_conflict_word:
        payload["status"] = "answered"
        tag = "conflict_to_answered"

    if tag != "kept_conflict":
        msgs[-1] = {**msgs[-1], "content": json.dumps(payload, ensure_ascii=False)}
        rec = {**rec, "messages": msgs}
    return rec, tag


def finalize_splits(work_dir: Path) -> dict[str, Any]:
    report: dict[str, Any] = {}

    # --- Dataset A (Extraction) ---
    ds_a_dir = work_dir / "dataset_a"
    a_in_path = ds_a_dir / "accepted_all.jsonl"
    a_ood_path = ds_a_dir / "accepted_ood_raw.jsonl"
    if a_in_path.exists():
        a_in = read_jsonl(a_in_path)
        a_buckets, a_stats = assign_group_split(a_in, ood_banks=OOD_HOLDOUT_BANKS)
        if a_ood_path.exists():
            a_ood = read_jsonl(a_ood_path)
            # Deduplicate by id while keeping OOD strictly isolated
            seen = {r["id"] for r in a_buckets["test_ood"]}
            for r in a_ood:
                if r["id"] not in seen:
                    a_buckets["test_ood"].append(r)
                    seen.add(r["id"])
        assert_no_ood_leakage(a_buckets["train"], OOD_HOLDOUT_BANKS)
        save_splits(
            {
                "train": a_buckets["train"],
                "val": a_buckets["val"],
                "test": a_buckets["test"],
                "ood": a_buckets["test_ood"],
            },
            ds_a_dir,
            "accepted",
        )
        report["dataset_a"] = {
            "counts": {
                "train": len(a_buckets["train"]),
                "val": len(a_buckets["val"]),
                "test": len(a_buckets["test"]),
                "ood": len(a_buckets["test_ood"]),
            },
            "unique_sha256": a_stats["unique_sha256"],
        }

    # --- Dataset D (Synthesis) ---
    ds_d_dir = work_dir / "dataset_d"
    d_in_path = ds_d_dir / "accepted_all.jsonl"
    if d_in_path.exists():
        norm_counts: Counter[str] = Counter()
        status_counts: Counter[str] = Counter()
        d_rows: list[dict[str, Any]] = []
        for rec in read_jsonl(d_in_path):
            fixed, tag = normalize_synthesis_record(rec)
            norm_counts[tag] += 1
            out = json.loads(fixed["messages"][-1]["content"])
            status_counts[out.get("status", "unknown")] += 1
            d_rows.append(fixed)
        d_buckets, d_stats = assign_group_split(d_rows, ood_banks=OOD_HOLDOUT_BANKS)
        assert_no_ood_leakage(d_buckets["train"], OOD_HOLDOUT_BANKS)
        save_splits(
            {
                "train": d_buckets["train"],
                "val": d_buckets["val"],
                "test": d_buckets["test"],
                "ood": d_buckets["test_ood"],
            },
            ds_d_dir,
            "accepted",
        )
        report["dataset_d"] = {
            "counts": {
                "train": len(d_buckets["train"]),
                "val": len(d_buckets["val"]),
                "test": len(d_buckets["test"]),
                "ood": len(d_buckets["test_ood"]),
            },
            "normalization": dict(norm_counts),
            "statuses": dict(status_counts),
            "unique_sha256": d_stats["unique_sha256"],
        }

    out_report = work_dir / "curation" / "teacher_split_report.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Split accepted teacher-drafted Datasets A and D.")
    parser.add_argument("--work-dir", type=Path, default=Path("/workspace/ml/work"))
    args = parser.parse_args()
    print(json.dumps(finalize_splits(args.work_dir), indent=2))


if __name__ == "__main__":
    main()
