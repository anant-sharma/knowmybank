"""Assemble immutable, secret-free `kmb-slm-dataset-v1/` bundle for private Kaggle Dataset upload."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from ml.datasets.split import assert_no_ood_leakage
from ml.privacy import find_pii_leaks
from ml.schemas import (
    BASE_MODEL_ID,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    OOD_HOLDOUT_BANKS,
    PINECONE_CLEAN_NAMESPACE,
    PINECONE_INDEX_NAME,
    export_json_schemas,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_OPAQUE_ID_KEYS = {"content_sha256", "doc_id", "vector_id", "id", "sha12"}


def _iter_text_values(obj: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(obj, str):
        texts.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in _OPAQUE_ID_KEYS:
                continue
            texts.extend(_iter_text_values(v))
    elif isinstance(obj, list):
        for item in obj:
            texts.extend(_iter_text_values(item))
    return texts


def _audit_jsonl_for_pii(path: Path) -> int:
    leaks = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if any(find_pii_leaks(t) for t in _iter_text_values(obj)):
                leaks += 1
    return leaks


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def package_kaggle_bundle(
    *,
    work_dir: Path,
    dist_dir: Path,
    bundle_name: str = "kmb-slm-dataset-v1",
    stage1_commit: str = "2873acb",
) -> dict[str, Any]:
    bundle_dir = dist_dir / bundle_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export JSON Schemas (single source of truth for GBNF/JSON Schema & evals)
    export_json_schemas(bundle_dir / "schemas")

    # 2. Copy datasets into standardized layout
    mapping = [
        # Router / Resolver (Datasets B + C)
        (work_dir / "dataset_bc" / "router_train.jsonl", bundle_dir / "router" / "train.jsonl"),
        (work_dir / "dataset_bc" / "router_val.jsonl", bundle_dir / "router" / "val.jsonl"),
        (work_dir / "dataset_bc" / "router_test.jsonl", bundle_dir / "router" / "test.jsonl"),
        (work_dir / "dataset_bc" / "router_test_ood.jsonl", bundle_dir / "router" / "test_ood.jsonl"),
        # Extractor (Dataset A — verified teacher outputs if available + prompt/gold queues)
        (work_dir / "dataset_a" / "accepted_train.jsonl", bundle_dir / "extractor" / "train.jsonl"),
        (work_dir / "dataset_a" / "accepted_val.jsonl", bundle_dir / "extractor" / "val.jsonl"),
        (work_dir / "dataset_a" / "accepted_test.jsonl", bundle_dir / "extractor" / "test_in_dist.jsonl"),
        (work_dir / "dataset_a" / "accepted_ood.jsonl", bundle_dir / "extractor" / "test_ood_kotak_hsbc.jsonl"),
        (work_dir / "dataset_a" / "human_gold_queue_400.jsonl", bundle_dir / "extractor" / "human_gold_queue_400.jsonl"),
        (work_dir / "dataset_a" / "gold_review" / "gold_eval_ood_kotak_hsbc.jsonl", bundle_dir / "extractor" / "gold_review" / "gold_eval_ood_kotak_hsbc.jsonl"),
        (work_dir / "dataset_a" / "gold_review" / "gold_eval_in_dist_unseen.jsonl", bundle_dir / "extractor" / "gold_review" / "gold_eval_in_dist_unseen.jsonl"),
        (work_dir / "dataset_a" / "gold_review" / "gold_audit_train_exposed.jsonl", bundle_dir / "extractor" / "gold_review" / "gold_audit_train_exposed.jsonl"),
        (work_dir / "dataset_a" / "gold_review" / "human_gold_review_index.csv", bundle_dir / "extractor" / "gold_review" / "human_gold_review_index.csv"),
        (work_dir / "dataset_a" / "gold_review" / "human_gold_review_summary.json", bundle_dir / "extractor" / "gold_review" / "human_gold_review_summary.json"),
        # Synthesizer (Dataset D)
        (work_dir / "dataset_d" / "accepted_train.jsonl", bundle_dir / "synthesizer" / "sft_train.jsonl"),
        (work_dir / "dataset_d" / "accepted_val.jsonl", bundle_dir / "synthesizer" / "sft_val.jsonl"),
        (work_dir / "dataset_d" / "accepted_test.jsonl", bundle_dir / "eval_frozen" / "synthesis_test_in_dist.jsonl"),
        (work_dir / "dataset_d" / "accepted_ood.jsonl", bundle_dir / "eval_frozen" / "synthesis_test_ood_kotak_hsbc.jsonl"),
        (work_dir / "dataset_d" / "abstention_sft.jsonl", bundle_dir / "synthesizer" / "abstention_sft.jsonl"),
        (work_dir / "dataset_d" / "counterfactual_swap_test.jsonl", bundle_dir / "eval_frozen" / "counterfactual_swap_test.jsonl"),
        (work_dir / "dataset_d" / "conflict_precedence_eval.jsonl", bundle_dir / "eval_frozen" / "conflict_precedence_eval.jsonl"),
        (work_dir / "dataset_bc" / "router_test.jsonl", bundle_dir / "eval_frozen" / "router_test.jsonl"),
        (work_dir / "dataset_bc" / "router_test_ood.jsonl", bundle_dir / "eval_frozen" / "router_test_ood.jsonl"),
        # Audit reports (no secrets)
        (work_dir / "curation" / "curation_report.json", bundle_dir / "reports" / "curation_report.json"),
        (work_dir / "curation" / "pinecone_v2_report.json", bundle_dir / "reports" / "pinecone_v2_report.json"),
    ]

    copied: list[str] = []
    for src, dst in mapping:
        if _copy_if_exists(src, dst):
            copied.append(str(dst.relative_to(bundle_dir)))

    # 3. Verify zero OOD leakage in any train file & zero PII leaks in any JSONL
    train_files = [
        bundle_dir / "router" / "train.jsonl",
        bundle_dir / "extractor" / "train.jsonl",
        bundle_dir / "synthesizer" / "sft_train.jsonl",
    ]
    for tf in train_files:
        if tf.exists():
            with tf.open("r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            assert_no_ood_leakage(rows, OOD_HOLDOUT_BANKS)

    file_stats: dict[str, dict[str, Any]] = {}
    checksum_lines: list[str] = []
    total_pii_leaks = 0
    for f in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        rel = str(f.relative_to(bundle_dir))
        digest = _sha256_file(f)
        checksum_lines.append(f"{digest}  {rel}")
        info: dict[str, Any] = {"sha256": digest, "bytes": f.stat().st_size}
        if f.suffix == ".jsonl":
            with f.open("r", encoding="utf-8") as fh:
                rows_count = sum(1 for line in fh if line.strip())
            leaks = _audit_jsonl_for_pii(f)
            total_pii_leaks += leaks
            info["rows"] = rows_count
            info["pii_leaks"] = leaks
        file_stats[rel] = info

    if total_pii_leaks > 0:
        raise RuntimeError(f"Refusing to package Kaggle bundle: {total_pii_leaks} PII leaks found!")

    manifest = {
        "bundle_name": bundle_name,
        "stage1_commit": stage1_commit,
        "base_model": BASE_MODEL_ID,
        "enable_thinking": False,
        "model_layout": "shared_base_two_lora_adapters",
        "adapters": ["adapter-router", "adapter-extractor-synth"],
        "ood_holdout_banks": list(OOD_HOLDOUT_BANKS),
        "pinecone_index": PINECONE_INDEX_NAME,
        "pinecone_namespace": PINECONE_CLEAN_NAMESPACE,
        "embedding_model": EMBEDDING_MODEL_ID,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "chunk_params": {"max_chars": 1800, "overlap_chars": 250, "min_chars": 80},
        "pii_leaks_total": total_pii_leaks,
        "copied_files": copied,
        "files": file_stats,
        "notes": [
            "Zero API keys or raw extracted-data/ files included.",
            "Upload ONLY as a PRIVATE Kaggle Dataset.",
            "Run ml.datasets.teacher_bootstrap to populate extractor/train.jsonl and synthesizer/sft_train.jsonl before training adapter-extractor-synth.",
        ],
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package private Kaggle dataset bundle.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work"),
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/dist"),
    )
    parser.add_argument("--bundle-name", default="kmb-slm-dataset-v1")
    parser.add_argument("--stage1-commit", default="2873acb")
    args = parser.parse_args()
    manifest = package_kaggle_bundle(
        work_dir=args.work_dir,
        dist_dir=args.dist_dir,
        bundle_name=args.bundle_name,
        stage1_commit=args.stage1_commit,
    )
    print(json.dumps({"bundle_dir": str(args.dist_dir / args.bundle_name), "files": len(manifest["files"]), "pii_leaks": manifest["pii_leaks_total"]}, indent=2))


if __name__ == "__main__":
    main()
