"""Offline frontier-teacher bootstrapping (Option 1) with rate limiting, resume & rejection sampling.

Default teacher endpoint (configured for KnowMyBank):
  base_url    = https://integrate.api.nvidia.com/v1
  model       = nvidia/nemotron-3.5-lightning-30b-a3b
  api_key_env = NVIDIA_API_KEY

NEVER used at inference time. Drafts structured labels for Dataset A (extraction) and
Dataset D (grounded synthesis), verifies every response against deterministic Pydantic,
substring-excerpt, numeric-containment, and PII-redaction checks, and keeps ONLY
passing examples labeled `teacher_verified`.

Rate-limiting safeguards:
  - Fixed minimum-interval pacer (`--rpm`, default 30 RPM for NVIDIA's typical ~40 RPM tier)
  - Respects HTTP `429 Retry-After` headers
  - Exponential backoff + jitter on `429`, `502`, `503`, `504`, and transient network errors
  - Line-by-line flush + automatic resume (skips IDs already present in `--raw-responses`)
  - Uses `response_format: json_schema` (auto-fallback to `json_object` on HTTP 400)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from ml.datasets.validators import verify_extraction_output, verify_grounded_answer
from ml.privacy import find_pii_leaks
from ml.schemas import (
    GroundedAnswerOutput,
    LabelSource,
    PageExtractionOutput,
)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_API_KEY_ENV = "NVIDIA_API_KEY"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL safely without splitting on Unicode line separators (\\u2028/\\u2029)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clean_teacher_json_text(raw: str) -> str:
    """Strip optional <think> blocks and markdown code fences from model JSON output."""
    text = _THINK_BLOCK_RE.sub("", raw or "").strip()
    fence = _CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    return text


def parse_retry_after_seconds(header_value: str | None) -> float | None:
    """Parse numeric HTTP Retry-After header seconds (returns None if absent/unparseable)."""
    if not header_value:
        return None
    try:
        secs = float(header_value.strip())
        return secs if secs >= 0 else None
    except ValueError:
        return None


class RateLimiter:
    """Thread-safe monotonic minimum-interval pacer to stay strictly below RPM caps."""

    def __init__(self, rpm: float, clock=time.monotonic, sleeper=time.sleep) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.min_interval = 60.0 / rpm
        self._clock = clock
        self._sleep = sleeper
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.min_interval
                    return
                sleep_for = self._next_allowed - now
            self._sleep(sleep_for)

    def push_back(self, delay_seconds: float) -> None:
        """Push the next allowed request window forward after a 429/backoff event."""
        with self._lock:
            target = self._clock() + max(0.0, delay_seconds)
            if target > self._next_allowed:
                self._next_allowed = target


def _schema_for_task(task: str) -> dict[str, Any]:
    if task == "extraction":
        return PageExtractionOutput.model_json_schema()
    if task == "synthesis":
        return GroundedAnswerOutput.model_json_schema()
    raise ValueError(f"Unsupported task: {task}")


def call_openai_compatible(
    *,
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    rate_limiter: RateLimiter,
    response_format: dict[str, Any] | None = None,
    disable_thinking: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_retries: int = 6,
    base_backoff_seconds: float = 2.0,
    max_backoff_seconds: float = 120.0,
    sleeper=time.sleep,
) -> tuple[str, dict[str, Any] | None]:
    """Call OpenAI-compatible chat completions with RPM pacing and Retry-After backoff."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    active_format = response_format

    for attempt in range(max_retries + 1):
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if active_format is not None:
            payload["response_format"] = active_format

        rate_limiter.wait()
        try:
            resp = client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= max_retries:
                raise
            delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt)) + random.uniform(0.0, 1.0)
            print(f"[teacher] network error ({type(exc).__name__}), retrying in {delay:.1f}s...", flush=True)
            rate_limiter.push_back(delay)
            sleeper(delay)
            continue

        # Fallback from json_schema -> json_object if endpoint rejects strict schema syntax
        if resp.status_code == 400 and active_format and active_format.get("type") == "json_schema":
            print("[teacher] HTTP 400 with json_schema; falling back to json_object", flush=True)
            active_format = {"type": "json_object"}
            continue

        if resp.status_code in RETRYABLE_STATUS_CODES:
            if attempt >= max_retries:
                resp.raise_for_status()
            retry_after = parse_retry_after_seconds(resp.headers.get("Retry-After"))
            if retry_after is not None:
                delay = min(max_backoff_seconds, retry_after + random.uniform(0.2, 1.0))
            else:
                delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt)) + random.uniform(0.0, 1.5)
            print(f"[teacher] HTTP {resp.status_code} rate/server limit, backing off {delay:.1f}s (attempt {attempt + 1}/{max_retries})", flush=True)
            rate_limiter.push_back(delay)
            sleeper(delay)
            continue

        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        content = choice["message"].get("content") or ""
        if finish_reason == "length" or not content.strip():
            print(
                f"[teacher] warning: finish_reason={finish_reason!r}, content_len={len(content)}",
                flush=True,
            )
        return content, active_format

    raise RuntimeError("Exhausted retries without response.")


def verify_and_filter_responses(
    *,
    task: str,
    responses_jsonl: Path,
    accepted_output: Path,
    rejected_output: Path,
) -> dict[str, Any]:
    """Filter teacher draft JSONL responses using deterministic verifiers."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in read_jsonl(responses_jsonl):
        raw_out = item.get("teacher_output", "")
        cleaned_out = clean_teacher_json_text(raw_out) if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
        source_text = item.get("source_text", "")
        if task == "extraction":
            ok, errs = verify_extraction_output(cleaned_out, source_text)
        elif task == "synthesis":
            ok, errs = verify_grounded_answer(cleaned_out, source_text)
        else:
            raise ValueError(f"Unsupported task: {task}")

        # Scan text payload for PII (skip opaque SHA256/ID metadata)
        if find_pii_leaks(cleaned_out) or find_pii_leaks(source_text):
            ok = False
            errs.append("pii_leak_in_record")

        if ok:
            record = {
                "id": item["id"],
                "task": task,
                "bank_code": item.get("bank_code"),
                "doc_id": item.get("doc_id"),
                "content_sha256": item.get("content_sha256"),
                "page_number": item.get("page_number"),
                "is_ood_holdout": item.get("is_ood_holdout", False),
                "teacher_model": item.get("teacher_model"),
                "label_source": LabelSource.TEACHER_VERIFIED.value,
                "source_text": source_text,
                "messages": item["messages"] + [{"role": "assistant", "content": cleaned_out}],
            }
            accepted.append(record)
        else:
            rejected.append({"id": item.get("id"), "errors": errs})

    accepted_output.parent.mkdir(parents=True, exist_ok=True)
    rejected_output.parent.mkdir(parents=True, exist_ok=True)
    with accepted_output.open("w", encoding="utf-8") as fh:
        for r in accepted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with rejected_output.open("w", encoding="utf-8") as fh:
        for r in rejected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(accepted) + len(rejected)
    return {
        "task": task,
        "total": total,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "pass_rate": round(len(accepted) / total, 4) if total else 0.0,
    }


def run_teacher_batch(
    *,
    task: str,
    prompts_jsonl: Path,
    raw_responses_jsonl: Path,
    accepted_output: Path,
    rejected_output: Path,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    rpm: float = 30.0,
    concurrency: int = 1,
    disable_thinking: bool = True,
    max_tokens: int = 4096,
    max_retries: int = 6,
    limit: int | None = None,
    use_json_schema: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise EnvironmentError(
            f"{api_key_env} is not set. Export it in your shell before running teacher drafting "
            "(never commit API keys to the repo or Kaggle)."
        )

    prompts = read_jsonl(prompts_jsonl)
    if limit is not None:
        prompts = prompts[:limit]

    raw_responses_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if resume and raw_responses_jsonl.exists():
        for existing in read_jsonl(raw_responses_jsonl):
            if existing.get("id"):
                done_ids.add(existing["id"])
        if done_ids:
            print(f"[teacher-{task}] resuming: skipping {len(done_ids)} already-drafted IDs", flush=True)

    pending = [p for p in prompts if p.get("id") not in done_ids]
    print(
        f"[teacher-{task}] model={model} | base_url={base_url} | rpm={rpm} | "
        f"concurrency={concurrency} | disable_thinking={disable_thinking} | "
        f"pending={len(pending)}/{len(prompts)}",
        flush=True,
    )

    response_format: dict[str, Any] | None
    if use_json_schema:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": f"kmb_{task}",
                "schema": _schema_for_task(task),
            },
        }
    else:
        response_format = {"type": "json_object"}

    rate_limiter = RateLimiter(rpm=rpm)
    mode = "a" if (resume and raw_responses_jsonl.exists()) else "w"
    t0 = time.time()
    write_lock = threading.Lock()
    format_lock = threading.Lock()
    shared_format: list[dict[str, Any] | None] = [response_format]
    completed = 0
    errors = 0

    def _process_one(client: httpx.Client, item: dict[str, Any]) -> tuple[dict[str, Any] | None, Exception | None]:
        try:
            with format_lock:
                fmt = shared_format[0]
            draft, used_fmt = call_openai_compatible(
                client=client,
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=item["messages"],
                rate_limiter=rate_limiter,
                response_format=fmt,
                disable_thinking=disable_thinking,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )
            if used_fmt != fmt:
                with format_lock:
                    shared_format[0] = used_fmt
            merged = dict(item)
            merged["teacher_model"] = model
            merged["teacher_output"] = draft
            return merged, None
        except Exception as exc:  # noqa: BLE001
            return None, exc

    limits = httpx.Limits(max_connections=max(4, concurrency * 2), max_keepalive_connections=max(2, concurrency))
    with httpx.Client(timeout=180.0, limits=limits) as client, raw_responses_jsonl.open(mode, encoding="utf-8") as out_fh:
        if concurrency <= 1:
            for item in pending:
                merged, exc = _process_one(client, item)
                if exc is not None:
                    raise exc
                assert merged is not None
                out_fh.write(json.dumps(merged, ensure_ascii=False) + "\n")
                out_fh.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(pending):
                    elapsed = time.time() - t0
                    eff_rpm = (completed / elapsed) * 60.0 if elapsed > 0 else 0.0
                    print(
                        f"[teacher-{task}] drafted {completed}/{len(pending)} "
                        f"(eff={eff_rpm:.1f} RPM, elapsed={elapsed:.1f}s)",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(_process_one, client, item): item.get("id") for item in pending}
                for fut in as_completed(futures):
                    rec_id = futures[fut]
                    merged, exc = fut.result()
                    if exc is not None:
                        errors += 1
                        print(f"[teacher-{task}] FAILED id={rec_id}: {exc}", flush=True)
                        continue
                    assert merged is not None
                    with write_lock:
                        out_fh.write(json.dumps(merged, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        completed += 1
                        if completed % 10 == 0 or completed + errors == len(pending):
                            elapsed = time.time() - t0
                            eff_rpm = (completed / elapsed) * 60.0 if elapsed > 0 else 0.0
                            print(
                                f"[teacher-{task}] drafted {completed}/{len(pending)} "
                                f"(errors={errors}, eff={eff_rpm:.1f} RPM, elapsed={elapsed:.1f}s)",
                                flush=True,
                            )

    stats = verify_and_filter_responses(
        task=task,
        responses_jsonl=raw_responses_jsonl,
        accepted_output=accepted_output,
        rejected_output=rejected_output,
    )
    stats["failed_requests"] = errors
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline teacher bootstrap + rate-limited drafting + rejection sampling.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="Verify an existing JSONL of teacher draft responses.")
    p_verify.add_argument("--task", choices=["extraction", "synthesis"], required=True)
    p_verify.add_argument("--responses", type=Path, required=True)
    p_verify.add_argument("--accepted", type=Path, required=True)
    p_verify.add_argument("--rejected", type=Path, required=True)

    p_run = sub.add_parser("draft", help="Call an OpenAI-compatible teacher API with rate limiting and verify outputs.")
    p_run.add_argument("--task", choices=["extraction", "synthesis"], required=True)
    p_run.add_argument("--prompts", type=Path, required=True)
    p_run.add_argument("--raw-responses", type=Path, required=True)
    p_run.add_argument("--accepted", type=Path, required=True)
    p_run.add_argument("--rejected", type=Path, required=True)
    p_run.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    p_run.add_argument("--rpm", type=float, default=30.0, help="Max requests per minute (default 30 for NVIDIA NIM).")
    p_run.add_argument("--concurrency", type=int, default=1, help="Parallel worker threads sharing the RPM limiter.")
    p_run.add_argument("--keep-thinking", action="store_true", help="Do not send chat_template_kwargs.enable_thinking=False.")
    p_run.add_argument("--max-tokens", type=int, default=4096)
    p_run.add_argument("--max-retries", type=int, default=6)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--json-object-only", action="store_true", help="Skip json_schema and send json_object.")
    p_run.add_argument("--no-resume", action="store_true", help="Overwrite raw responses instead of resuming.")

    args = parser.parse_args()
    try:
        if args.cmd == "verify":
            stats = verify_and_filter_responses(
                task=args.task,
                responses_jsonl=args.responses,
                accepted_output=args.accepted,
                rejected_output=args.rejected,
            )
        else:
            stats = run_teacher_batch(
                task=args.task,
                prompts_jsonl=args.prompts,
                raw_responses_jsonl=args.raw_responses,
                accepted_output=args.accepted,
                rejected_output=args.rejected,
                base_url=args.base_url,
                model=args.model,
                api_key_env=args.api_key_env,
                rpm=args.rpm,
                concurrency=args.concurrency,
                disable_thinking=not args.keep_thinking,
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
                limit=args.limit,
                use_json_schema=not args.json_object_only,
                resume=not args.no_resume,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
