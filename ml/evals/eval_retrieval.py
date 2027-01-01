"""Independent Pinecone Recall@k / MRR@k evaluator so retrieval misses != SLM errors."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ml.schemas import EMBEDDING_MODEL_ID, PINECONE_CLEAN_NAMESPACE, PINECONE_INDEX_NAME


def evaluate_retrieval(
    *,
    queries_jsonl: Path,
    output_path: Path,
    index_name: str = PINECONE_INDEX_NAME,
    namespace: str = PINECONE_CLEAN_NAMESPACE,
    embedding_model: str = EMBEDDING_MODEL_ID,
    cache_path: Path = Path("/home/ubuntu/projects/knowmybank/extracted-data/models"),
    top_k: int = 8,
) -> dict[str, Any]:
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise EnvironmentError("PINECONE_API_KEY is required.")

    from fastembed import TextEmbedding
    from pinecone import Pinecone

    items = [json.loads(l) for l in queries_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    embedder = TextEmbedding(model_name=embedding_model, cache_dir=str(cache_path))
    vectors = [v.tolist() for v in embedder.embed([i["query"] for i in items])]

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    hits_at = {1: 0, 3: 0, 5: 0, 8: 0}
    mrr_sum = 0.0
    for item, vec in zip(items, vectors, strict=True):
        gold_doc = item.get("doc_id")
        resp = index.query(
            vector=vec,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
            filter={"bank_code": {"$eq": item["bank_code"]}},
        )
        matches = resp.get("matches", []) if isinstance(resp, dict) else getattr(resp, "matches", [])
        retrieved_docs = [
            ((m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}).get("doc_id")
            for m in matches
        ]
        rank = None
        for r_idx, did in enumerate(retrieved_docs, start=1):
            if did == gold_doc:
                rank = r_idx
                break
        if rank is not None:
            mrr_sum += 1.0 / rank
            for k in hits_at:
                if rank <= k:
                    hits_at[k] += 1

    n = len(items) or 1
    report = {
        "index_name": index_name,
        "namespace": namespace,
        "embedding_model": embedding_model,
        "queries_evaluated": len(items),
        "recall_at_1": round(hits_at[1] / n, 4),
        "recall_at_3": round(hits_at[3] / n, 4),
        "recall_at_5": round(hits_at[5] / n, 4),
        "recall_at_8": round(hits_at[8] / n, 4),
        "mrr": round(mrr_sum / n, 4),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Pinecone retrieval Recall@k independently of SLM.")
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--namespace", default=PINECONE_CLEAN_NAMESPACE)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("/home/ubuntu/projects/knowmybank/extracted-data/models"),
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                evaluate_retrieval(
                    queries_jsonl=args.queries,
                    output_path=args.output,
                    namespace=args.namespace,
                    cache_path=args.cache_path,
                ),
                indent=2,
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
