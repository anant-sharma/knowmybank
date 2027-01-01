"""Publish a clean Pinecone namespace (`indian-banks-v2`) from curated Stage 0 documents.

Copies vectors bit-for-bit from `indian-banks-v1` -> `indian-banks-v2` using deterministic
`{doc_id}::{sha12}::` ID prefixes. Never deletes or mutates `indian-banks-v1`.
Re-validates PII redaction on metadata.text before upserting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ml.privacy import find_pii_leaks, redact_sensitive_text
from ml.schemas import (
    PINECONE_CLEAN_NAMESPACE,
    PINECONE_INDEX_NAME,
    PINECONE_SOURCE_NAMESPACE,
)


def _iter_prefix_ids(index: Any, prefix: str, namespace: str) -> list[str]:
    ids: list[str] = []
    # Pinecone SDK v6+ list() yields pages (list[str]) or a generator of id lists.
    for page in index.list(prefix=prefix, namespace=namespace):
        if isinstance(page, str):
            ids.append(page)
        elif isinstance(page, (list, tuple)):
            ids.extend(str(x) for x in page)
        elif hasattr(page, "vectors"):
            ids.extend(str(v.id) for v in page.vectors)
        else:
            ids.append(str(page))
    return ids


def _fetch_records(index: Any, ids: list[str], namespace: str, batch_size: int = 100) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        resp = index.fetch(ids=chunk, namespace=namespace)
        vectors_map = resp.get("vectors", {}) if isinstance(resp, dict) else getattr(resp, "vectors", {})
        for vid, vec_obj in vectors_map.items():
            if isinstance(vec_obj, dict):
                values = vec_obj.get("values")
                metadata = dict(vec_obj.get("metadata") or {})
            else:
                values = getattr(vec_obj, "values", None)
                metadata = dict(getattr(vec_obj, "metadata", None) or {})
            if values is None:
                continue
            text = metadata.get("text")
            if isinstance(text, str):
                cleaned = redact_sensitive_text(text)
                if find_pii_leaks(cleaned):
                    raise RuntimeError(f"PII leak persisted after redaction in vector {vid}")
                metadata["text"] = cleaned
            records.append({"id": str(vid), "values": list(values), "metadata": metadata})
    return records


def publish_clean_namespace(
    *,
    curated_manifest_path: Path,
    report_output_path: Path,
    index_name: str = PINECONE_INDEX_NAME,
    source_namespace: str = PINECONE_SOURCE_NAMESPACE,
    target_namespace: str = PINECONE_CLEAN_NAMESPACE,
    batch_size: int = 100,
    dry_run: bool = False,
    limit_docs: int | None = None,
) -> dict[str, Any]:
    docs = [
        json.loads(line)
        for line in curated_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit_docs is not None:
        docs = docs[:limit_docs]

    expected_vectors = sum(int(d.get("vectors_upserted") or 0) for d in docs)

    if dry_run:
        summary = {
            "dry_run": True,
            "index_name": index_name,
            "source_namespace": source_namespace,
            "target_namespace": target_namespace,
            "docs_selected": len(docs),
            "expected_vectors": expected_vectors,
        }
        report_output_path.parent.mkdir(parents=True, exist_ok=True)
        report_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise EnvironmentError("PINECONE_API_KEY is required (pass via env or .env, never commit).")

    from pinecone import Pinecone

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    copied_docs = 0
    copied_vectors = 0
    missing_docs: list[dict[str, Any]] = []
    pending_upsert: list[dict[str, Any]] = []
    t0 = time.time()

    for idx, doc in enumerate(docs, start=1):
        doc_id = doc["doc_id"]
        sha12 = doc.get("sha12") or (doc.get("latest_sha256") or "")[:12]
        prefix = f"{doc_id}::{sha12}::" if sha12 else f"{doc_id}::"
        ids = _iter_prefix_ids(index, prefix, source_namespace)
        if not ids:
            # Fallback to doc_id prefix in case of legacy ID format
            ids = _iter_prefix_ids(index, f"{doc_id}::", source_namespace)
        if not ids:
            missing_docs.append({"doc_id": doc_id, "prefix": prefix, "expected": doc.get("vectors_upserted")})
            continue

        records = _fetch_records(index, ids, source_namespace, batch_size=batch_size)
        pending_upsert.extend(records)
        copied_docs += 1

        while len(pending_upsert) >= batch_size:
            batch = pending_upsert[:batch_size]
            pending_upsert = pending_upsert[batch_size:]
            index.upsert(vectors=batch, namespace=target_namespace)
            copied_vectors += len(batch)

        if idx % 100 == 0 or idx == len(docs):
            print(
                f"[pinecone-v2] {idx}/{len(docs)} docs processed | "
                f"copied_vectors={copied_vectors + len(pending_upsert)} | "
                f"missing_docs={len(missing_docs)} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if pending_upsert:
        index.upsert(vectors=pending_upsert, namespace=target_namespace)
        copied_vectors += len(pending_upsert)

    # Brief settle then verify stats
    time.sleep(3.0)
    raw_stats = index.describe_index_stats()
    stats_dict = raw_stats.to_dict() if hasattr(raw_stats, "to_dict") else dict(raw_stats)
    namespaces = stats_dict.get("namespaces") or {}
    v1_count = (namespaces.get(source_namespace) or {}).get("vector_count")
    v2_count = (namespaces.get(target_namespace) or {}).get("vector_count")

    summary = {
        "dry_run": False,
        "index_name": index_name,
        "source_namespace": source_namespace,
        "target_namespace": target_namespace,
        "docs_selected": len(docs),
        "docs_copied": copied_docs,
        "docs_missing_in_v1": len(missing_docs),
        "missing_docs_sample": missing_docs[:20],
        "expected_vectors": expected_vectors,
        "copied_vectors": copied_vectors,
        "pinecone_v1_vector_count": v1_count,
        "pinecone_v2_vector_count": v2_count,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy curated KnowMyBank vectors to indian-banks-v2.")
    parser.add_argument(
        "--curated-manifest",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/curation/curated_manifest.jsonl"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/ml/work/curation/pinecone_v2_report.json"),
    )
    parser.add_argument("--index-name", default=PINECONE_INDEX_NAME)
    parser.add_argument("--source-namespace", default=PINECONE_SOURCE_NAMESPACE)
    parser.add_argument("--target-namespace", default=PINECONE_CLEAN_NAMESPACE)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        summary = publish_clean_namespace(
            curated_manifest_path=args.curated_manifest,
            report_output_path=args.report_output,
            index_name=args.index_name,
            source_namespace=args.source_namespace,
            target_namespace=args.target_namespace,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            limit_docs=args.limit_docs,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
