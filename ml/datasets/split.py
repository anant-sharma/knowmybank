"""Strict split hygiene utility: group by content_sha256 and hold out KOTAK + HSBC for OOD eval."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.schemas import OOD_HOLDOUT_BANKS


def assign_group_split(
    records: list[dict[str, Any]],
    *,
    ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS,
    train_pct: int = 80,
    val_pct: int = 10,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Assign records to train/val/test/test_ood with zero content_sha256 or OOD-bank leakage."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
        "test_ood": [],
    }
    group_sets: dict[str, set[str]] = {k: set() for k in buckets}

    for rec in records:
        bank = (rec.get("bank_code") or "").upper()
        if bank in ood_banks or rec.get("is_ood_holdout"):
            split = "test_ood"
        else:
            group_key = rec.get("content_sha256") or rec.get("doc_id") or rec.get("id") or ""
            h = int(hashlib.sha256(str(group_key).encode("utf-8")).hexdigest()[:8], 16) % 100
            if h < train_pct:
                split = "train"
            elif h < train_pct + val_pct:
                split = "val"
            else:
                split = "test"
        buckets[split].append(rec)
        g = rec.get("content_sha256")
        if g:
            group_sets[split].add(g)

    # Assert strict zero overlap across non-empty splits
    split_names = list(buckets.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = group_sets[split_names[i]] & group_sets[split_names[j]]
            if overlap:
                raise AssertionError(
                    f"content_sha256 leakage detected between {split_names[i]} and {split_names[j]}: {len(overlap)} groups"
                )

    stats = {
        "counts": {k: len(v) for k, v in buckets.items()},
        "unique_sha256": {k: len(v) for k, v in group_sets.items()},
        "banks_by_split": {k: dict(Counter(r.get("bank_code") for r in v)) for k, v in buckets.items()},
    }
    return buckets, stats


def assert_no_ood_leakage(train_records: list[dict[str, Any]], ood_banks: tuple[str, ...] = OOD_HOLDOUT_BANKS) -> None:
    """Raise AssertionError if any OOD holdout bank appears inside a training split."""
    leaked = [r.get("id") for r in train_records if (r.get("bank_code") or "").upper() in ood_banks]
    if leaked:
        raise AssertionError(f"OOD bank leakage in training split! {len(leaked)} records: {leaked[:5]}")


def save_splits(buckets: dict[str, list[dict[str, Any]]], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in buckets.items():
        path = output_dir / f"{prefix}_{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
