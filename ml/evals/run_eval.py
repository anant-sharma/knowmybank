"""Frozen eval runner for KnowMyBank SLMs against OpenAI-compatible `llama-server`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from ml.evals.metrics import (
    PROMOTION_GATES,
    score_abstention_predictions,
    score_conflict_predictions,
    score_counterfactual_predictions,
    score_extraction_predictions,
    score_router_predictions,
)
from ml.schemas import (
    GroundedAnswerOutput,
    PageExtractionOutput,
    ResolverOutput,
    RouterToolCall,
)

SCHEMA_BY_BUCKET = {
    "router": RouterToolCall,
    "resolver": ResolverOutput,
    "extraction": PageExtractionOutput,
    "counterfactual": GroundedAnswerOutput,
    "abstention": GroundedAnswerOutput,
    "conflict": GroundedAnswerOutput,
}


def query_llama_server(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [m for m in messages if m["role"] != "assistant"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Explicitly disable Qwen3 thinking mode at serving time
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "kmb_output", "schema": json_schema},
        }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(base_url.rstrip("/") + "/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def run_bucket(
    *,
    bucket: str,
    input_jsonl: Path,
    base_url: str,
    model: str,
    limit: int | None = None,
    use_json_schema: bool = True,
) -> dict[str, Any]:
    records = [json.loads(l) for l in input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        records = records[:limit]

    schema = SCHEMA_BY_BUCKET[bucket].model_json_schema() if use_json_schema else None
    t0 = time.time()
    preds: list[str] = []
    for rec in records:
        rec_bucket = rec.get("task", bucket)
        rec_schema = (
            SCHEMA_BY_BUCKET.get(rec_bucket, SCHEMA_BY_BUCKET[bucket]).model_json_schema()
            if use_json_schema
            else None
        )
        preds.append(
            query_llama_server(
                base_url=base_url,
                model=model,
                messages=rec["messages"],
                json_schema=rec_schema,
            )
        )

    elapsed = time.time() - t0
    if bucket in ("router", "resolver"):
        metrics = score_router_predictions(records, preds)
    elif bucket == "extraction":
        metrics = score_extraction_predictions(records, preds)
    elif bucket == "counterfactual":
        metrics = score_counterfactual_predictions(records, preds)
    elif bucket == "abstention":
        metrics = score_abstention_predictions(records, preds)
    elif bucket == "conflict":
        metrics = score_conflict_predictions(records, preds)
    else:
        raise ValueError(f"Unknown bucket: {bucket}")

    metrics["elapsed_seconds"] = round(elapsed, 2)
    metrics["avg_latency_ms"] = round((elapsed / max(len(records), 1)) * 1000, 1)
    metrics["gates"] = PROMOTION_GATES
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate llama-server against frozen KnowMyBank eval JSONL.")
    parser.add_argument("--bucket", choices=list(SCHEMA_BY_BUCKET.keys()), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="kmb-qwen3-1.7b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-json-schema", action="store_true")
    args = parser.parse_args()

    try:
        report = run_bucket(
            bucket=args.bucket,
            input_jsonl=args.input,
            base_url=args.base_url,
            model=args.model,
            limit=args.limit,
            use_json_schema=not args.no_json_schema,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
