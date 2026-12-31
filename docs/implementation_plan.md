# KnowMyBank — Implementation Plan (Local 0.5B–2.5B SLM Edition)

## Goal Description

Build **KnowMyBank**, a local-first, AI-powered banking intelligence platform and product library for India. In the MVP, it covers the **top 5 Indian banks** (`HDFC Bank`, `ICICI Bank`, `SBI`, `Axis Bank`, `Kotak Mahindra Bank`) across **Credit Cards**, **Savings Accounts**, and **Debit Cards** (with a **Loans** schema ready for Phase 2).

Instead of relying on frontier APIs at inference time, KnowMyBank runs **fine-tuned 0.5B–2.5B Small Language Models (SLMs)** locally with **constrained JSON decoding**. To make SLMs match or outperform frontier models in this domain, the architecture enforces one core separation of responsibilities:

- **SLMs never memorize bank terms or perform reward math.**
- **SQLite + FTS5 + local vectors** hold all versioned, citation-backed product facts and MITC/SOC fine print.
- **A deterministic Python optimizer** performs all reward, cap, exclusion, fuel-waiver, and GST-adjusted forex arithmetic.
- **SLMs handle strictly three narrow tasks:**
  1. **Extraction (Ingestion):** Raw HTML/Markdown table or MITC/SOC PDF page → strict JSON matching Pydantic schemas with verbatim excerpts & page numbers.
  2. **Routing, Slot-Filling & Disambiguation (Chat):** User message + wallet → exact tool calls (or a clarifying question when a variant is ambiguous).
  3. **Grounded Synthesis (Chat):** Tool output + retrieved snippets → concise, citation-backed answer with zero invented numbers (and abstention when ungrounded).

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline: Data Curation, Training & Eval (No Frontier Needed at Runtime)"]
        RAW["Archived MITC / SOC PDFs<br/>& Official Bank HTML"]
        GEN["Dataset Builders<br/>(synthetic + optional offline teacher<br/>+ programmatic rejection sampling)"]
        TRN["SLM Fine-Tuning<br/>(SFT -> optional GRPO/DPO<br/>with Python verifiers)"]
        EVAL["Frozen Eval Suite & Gates<br/>(OOD bank, counterfactual swaps,<br/>FP16 vs Q8 vs Q4 regression)"]
        RAW --> GEN --> TRN --> EVAL
    end

    subgraph Ingestion["1. Ingestion & Extraction Pipeline"]
        SEED["Seed Registry & Search Discovery<br/>(official bank domains)"]
        FETCH["Polite Fetcher<br/>(httpx + Chromium/Playwright for JS)"]
        PDF["PDF & Table Parser<br/>(pymupdf / pdfplumber)"]
        SNAP["Content-Addressed Snapshot Store<br/>(SHA-256 raw HTML/PDF archive)"]
        EXT["SLM Extractor (1.5B-2.5B)<br/>+ Constrained JSON Decoding"]
        DIFF["Version Differ & Validator<br/>(Pydantic schemas + substring check)"]
    end

    subgraph Storage["2. Local-First Knowledge Store"]
        DB[("SQLite 3.46<br/>Relational Tables + Versions")]
        FTS["FTS5 Full-Text Index<br/>(aliases, terms, fine print)"]
        VEC["Local Vector Store<br/>(sqlite-vec or numpy BLOB cosine)"]
    end

    subgraph Core["3. Local SLM & Deterministic Intelligence"]
        RES["Hybrid Variant Resolver<br/>(alias + FTS5 + local embeddings)"]
        OPT["Deterministic Card Optimizer<br/>(reward math, caps, exclusions, forex+GST)"]
        RTR["SLM Router / Slot-Filler (0.5B-1B)<br/>+ Constrained Tool-Call Grammar"]
        SYN["SLM Grounded Synthesizer (1.5B-2.5B)<br/>(strictly cites tool outputs)"]
    end

    subgraph App["4. Delivery Layer"]
        API["FastAPI REST + SSE Backend"]
        WEB["React + TypeScript + Tailwind UI<br/>(Chat, Library, Dossier, Optimizer, Compare, Admin)"]
    end

    EVAL -. "approved quantized checkpoint" .-> EXT
    EVAL -. "approved quantized checkpoint" .-> RTR
    EVAL -. "approved quantized checkpoint" .-> SYN

    SEED --> FETCH --> SNAP
    FETCH --> PDF --> SNAP
    SNAP --> EXT --> DIFF
    DIFF --> DB
    DIFF --> FTS
    DIFF --> VEC

    DB --> RES
    FTS --> RES
    VEC --> RES
    DB --> OPT
    RTR --> RES
    RTR --> OPT
    RES --> SYN
    OPT --> SYN
    SYN --> API --> WEB
    DB --> API
    OPT --> API
```

---

## User Review Required

> [!IMPORTANT]
> **SLM Design Principle (Zero Memorization, Zero LLM Math):** A `0.5B–2.5B` model will NOT be trained to recall current Indian bank fees or calculate cashback/forex math. `0.5B–1B` is used for routing, disambiguation, and slot extraction; **`1.5B–2.5B`** is the recommended floor for dense multi-column MITC/SOC table extraction and faithful grounded synthesis. **Constrained decoding** (XGrammar / Outlines / `llama.cpp` GBNF) is mandatory to guarantee 100% schema-valid JSON outputs.

> [!IMPORTANT]
> **Quantization Regression Risk:** 4-bit quantization (`Q4_K_M` / `INT4`) can noticeably degrade strict JSON adherence and exact number copying on `0.5B–1.5B` models. Every release checkpoint **must** pass the frozen evaluation suite in its exact deployment quantization (`FP16` vs `Q8_0` vs `Q4_K_M` delta check) before promotion.

> [!IMPORTANT]
> **Anti-Bot / CAPTCHA Handling Policy:** Major Indian bank portals sometimes deploy WAFs or JS challenges. KnowMyBank will **never** solve or bypass CAPTCHAs/anti-bot gates. Blocked URLs are logged as `blocked_manual_required`, and the Admin UI + CLI support **manual PDF/HTML upload** alongside polite automated crawling.

> [!IMPORTANT]
> **Privacy & No Sensitive Financial Data:** Users only provide **product/variant names** and optional approximate spend profiles. A deterministic sanitizer redacts patterns resembling card numbers (Luhn-valid 13–19 digits), CVVs, PANs, Aadhaar numbers, and OTPs before passing text to the local model or logs.

> [!WARNING]
> **Local Runtime Observations (Python 3.14 & Node 22):**
> - The machine currently has **Python 3.14.4** (`pip 25.1.1`, `sqlite3 3.46.1`), **Node v22.22.1** (`corepack`, no global `npm` binary), **Docker**, and **Chromium** (`/snap/bin/chromium`).
> - ML/native packages (`torch`, `transformers`, `trl`, `peft`, `sqlite-vec`, `pymupdf`, `playwright`, `outlines`/`xgrammar`) often lag on Python 3.14. Plan for a dedicated **Python 3.12** environment (or Docker image) for `ml/` training/serving if wheels are missing, with pure-Python fallbacks (`pdfplumber`/`pypdf`, `numpy` BLOB cosine vectors) in `backend/`.

---

## Open Questions

> [!IMPORTANT]
> Confirm your preferences when ready to execute (defaults are shown):
> 1. **Serving Topology:** Prefer **two tiny specialists** (`router-0.6b–1b` + `extractor-synthesizer-1.5b–2.5b`) *(recommended for sharper tool accuracy & lower chat latency)*, or a **single multi-task `1.5B–2.5B` checkpoint**?
> 2. **Base Model Family:** Any preference among open-weight instruction bases (e.g., `Qwen2.5` / `Qwen3` `0.6B–1.7B`, `Gemma 3` `1B`, `Llama 3.2` `1B`, `SmolLM2/3`)?
> 3. **Label Bootstrapping:** Use an offline frontier teacher (strictly during *training dataset generation*, discarded at runtime) + programmatic rejection sampling + human review of 300–500 gold pages, OR pure rule-based parsing + manual annotation?
> 4. **Target Inference Hardware:** CPU-only via `llama.cpp` (`Q8_0` / `Q4_K_M` GGUF) or GPU via `vLLM` / `SGLang`?
> 5. **Frontend & Seed Data:** OK to enable `pnpm` via `corepack` (or Docker Compose) for the React + Vite UI, and include a clearly flagged golden seed dataset (~10–15 popular HDFC/ICICI/SBI/Axis/Kotak products) so the app and optimizer work immediately out of the box?

---

## Proposed Changes

### Repository Layout

```text
knowmybank/
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint, CORS, routers, SSE
│   │   ├── config.py                 # Settings (local SLM endpoints, DB, crawl limits)
│   │   ├── db/
│   │   │   ├── database.py           # SQLite connection, WAL mode, pragmas, migrations
│   │   │   ├── schema.sql            # Relational + FTS5 + vector tables + Loan stub
│   │   │   └── repository.py         # Typed CRUD, versioning, hybrid search helpers
│   │   ├── models/
│   │   │   ├── domain.py             # Pydantic v2 schemas (shared with constrained decoding)
│   │   │   ├── optimizer.py          # Optimization request/response & breakdown models
│   │   │   └── api.py                # REST/SSE request & response DTOs
│   │   ├── llm/
│   │   │   ├── slm_client.py         # OpenAI-compatible local SLM client (llama.cpp / vLLM / SGLang)
│   │   │   ├── grammars.py           # JSON Schemas / GBNF exports from Pydantic models
│   │   │   ├── embeddings.py         # Local embeddings (fastembed/bge-small/nomic) + FTS5 fallback
│   │   │   └── prompts.py            # Compact SLM-tuned prompts (router, extractor, synthesizer)
│   │   ├── ingestion/
│   │   │   ├── registry.py           # Official domains & seed URLs (HDFC, ICICI, SBI + SBI Card, Axis, Kotak)
│   │   │   ├── discovery.py          # Sitemap / link / optional search discovery (official domains only)
│   │   │   ├── fetcher.py            # Polite httpx fetcher + Playwright fallback + robots.txt check
│   │   │   ├── parser.py             # HTML table->Markdown cleaner + page-tagged PDF extractor
│   │   │   ├── snapshot_store.py     # SHA-256 content-addressed archive in data/snapshots/
│   │   │   ├── extractor.py          # SLM structured extraction + verbatim excerpt verification
│   │   │   ├── differ.py             # Field-level diffing, version bumping, devaluation detection
│   │   │   └── pipeline.py           # Orchestrator (sync CLI + background job runner)
│   │   ├── services/
│   │   │   ├── privacy.py            # Luhn card-number / CVV / PAN / Aadhaar / OTP redaction
│   │   │   ├── resolver.py           # Alias + FTS5 + local vector hybrid variant resolver
│   │   │   ├── optimizer.py          # Deterministic multi-card benefit & GST-aware cost calculator
│   │   │   ├── comparator.py         # Side-by-side comparison matrix builder
│   │   │   └── agent.py              # Router SLM -> Python tools -> Synthesizer SLM (SSE stream)
│   │   └── routers/
│   │       ├── products.py           # /api/banks, /api/products, /api/products/{slug}, /api/compare
│   │       ├── optimizer.py          # /api/optimize/transaction, /api/optimize/wallet
│   │       ├── chat.py               # /api/chat (SSE streaming)
│   │       └── ingestion.py          # /api/admin/sources, /api/admin/crawl, /api/admin/upload, /api/admin/changes
│   ├── cli.py                        # init-db, seed, crawl, ingest-pdf, optimize, chat
│   ├── tests/
│   │   ├── fixtures/
│   │   ├── test_schema_and_repo.py
│   │   ├── test_parser_and_extractor.py
│   │   ├── test_differ.py
│   │   ├── test_resolver.py
│   │   ├── test_optimizer.py
│   │   ├── test_privacy.py
│   │   └── test_api.py
│   └── data/                         # gitignored runtime data (knowmybank.db, snapshots/)
├── ml/
│   ├── pyproject.toml                # Isolated Python 3.12 ML/eval environment
│   ├── datasets/
│   │   ├── schemas.py                # Dataset JSONL contracts (A-E)
│   │   ├── build_extraction.py       # MITC/SOC table -> JSON builder + rejection sampling
│   │   ├── build_resolver.py         # Alias / typo / disambiguation generator
│   │   ├── build_tool_calls.py       # Programmatic SQLite -> query/tool-call pairs + Hinglish
│   │   ├── build_synthesis.py        # Grounded synthesis + counterfactual & abstention pairs
│   │   ├── build_diffs.py            # Optional version-diff classification dataset
│   │   ├── validators.py             # Pydantic + exact-substring + numeric containment filters
│   │   └── split.py                  # Hash-based & held-out-bank (Kotak) split enforcement
│   ├── training/
│   │   ├── configs/
│   │   │   ├── router_sft.yaml       # 0.5B-1B SFT (LoRA/QLoRA or full FT)
│   │   │   ├── extractor_sft.yaml    # 1.5B-2.5B SFT (extraction + synthesis)
│   │   │   └── grpo_verifiers.yaml   # Optional Stage 2 RLVR/GRPO or DPO config
│   │   ├── verifiers.py              # Deterministic reward functions for GRPO/DPO
│   │   ├── train_sft.py              # TRL / PEFT training entrypoint
│   │   ├── train_rlvr.py             # GRPO / DPO post-training entrypoint
│   │   └── export_quantize.py        # Merge LoRA -> GGUF / AWQ / FP16 export
│   ├── evals/
│   │   ├── golden/                   # Frozen versioned eval JSONL specs (never trained on)
│   │   ├── eval_extraction.py        # Schema validity, exact numeric F1, GST flag, excerpt grounding, OOD bank
│   │   ├── eval_tool_calling.py      # Tool name & JSON arg exact match, disambiguation F1, multi-turn
│   │   ├── eval_faithfulness.py      # Counterfactual number-swap, ungrounded-number rate, citations, abstention
│   │   ├── eval_safety.py            # PII/PAN/card-number refusal & unindexed-bank checks
│   │   ├── eval_quantization.py      # FP16 vs Q8_0 vs Q4_K_M delta + TTFT/tok-s/RAM report
│   │   └── run_eval.py               # Single gate runner returning pass/fail + JSON report
│   └── serving/
│       ├── llama_cpp.compose.yml     # Local CPU/GPU GGUF serving with GBNF support
│       └── vllm.compose.yml          # GPU serving with XGrammar structured outputs
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── lib/api.ts                # Typed API client + SSE stream reader
│       ├── lib/wallet.ts             # localStorage wallet persistence (names/IDs only)
│       ├── components/
│       │   ├── Layout.tsx
│       │   ├── CitationBadge.tsx
│       │   ├── ProductCard.tsx
│       │   ├── WalletDrawer.tsx
│       │   ├── BreakdownChart.tsx
│       │   └── ChargeTable.tsx
│       └── pages/
│           ├── ChatPage.tsx
│           ├── LibraryPage.tsx
│           ├── ProductDetailPage.tsx
│           ├── OptimizerPage.tsx
│           ├── ComparePage.tsx
│           └── IngestionPage.tsx
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

### Component 1: Domain Schema & Database (`backend/app/db/`, `backend/app/models/`)

Hybrid **relational + JSON + FTS5 + vector** SQLite store:
- **Exact numeric columns** (`annual_fee_inr`, `forex_markup_pct`, `fee_gst_exclusive`, `mab_metro_inr`) power SQL filtering and deterministic math.
- **Normalized child tables** (`reward_rules`, `fee_items`, `perks`, `product_aliases`) eliminate guesswork on caps, exclusions, and milestones.
- **`document_chunks` + `products_fts` (FTS5) + local vector embeddings** power fine-print Q&A and hybrid variant resolution.
- **`loan_details` table stub** created now for Phase 2 compatibility.

#### [NEW] `backend/app/db/schema.sql`
Tables:
- `banks`, `products`, `product_aliases`
- `credit_card_details`, `savings_account_details`, `debit_card_details`, `loan_details` *(Phase 2 stub)*
- `reward_rules`, `fee_items`, `perks`
- `source_documents` (`url`, `source_type`, `content_sha256`, `local_snapshot_path`, `crawl_status`, `effective_date`, `fetched_at`)
- `citations` (`source_document_id`, `page_number`, `section_heading`, `excerpt`)
- `product_versions` (`version_number`, `snapshot_json`, `diff_json`, `review_status`)
- `document_chunks` + `document_chunks_fts` + `products_fts`
- `ingestion_jobs`

#### [NEW] `backend/app/models/domain.py`
Pydantic v2 models serving triple duty: **DB/API validation**, **dataset validation (`ml/datasets/validators.py`)**, and **constrained decoding JSON Schema exports (`backend/app/llm/grammars.py`)**. Includes bounds validators (`0 <= forex_markup_pct <= 10`, `gst_rate_pct = 18.0`, mandatory `excerpt` + `page_number` on extracted rules).

---

### Component 2: Local SLM Serving & Embeddings Layer (`backend/app/llm/`)

#### [NEW] `backend/app/llm/slm_client.py`
Replaces frontier API coupling with a clean OpenAI-compatible local runtime client (works identically against `llama.cpp` server, `vLLM`, `SGLang`, or `Ollama`):
- `ROUTER_SLM_URL` / `ROUTER_SLM_MODEL` (e.g., `knowmybank-router-0.6b` or `1b`)
- `EXTRACTOR_SLM_URL` / `EXTRACTOR_SLM_MODEL` (e.g., `knowmybank-extractor-1.7b` or `2.5b`)
- `SYNTHESIZER_SLM_URL` / `SYNTHESIZER_SLM_MODEL` (can share the `1.5B–2.5B` checkpoint with extractor using distinct task prompts/LoRA adapters)
- Enforces **constrained JSON decoding** (`response_format={"type": "json_schema", ...}` or `grammar=<gbnf>`) on all router and extractor calls.
- Supports **optional offline benchmark/teacher override** strictly for `ml/evals/` side-by-side comparisons against frontier baselines (never required at runtime).

#### [NEW] `backend/app/llm/grammars.py`
Exports strict JSON Schemas and optional GBNF grammars directly from Pydantic models (`ExtractionResult`, `RouterDecision`, `ToolCall`, `DiffLabel`) so backend schemas and SLM output constraints never drift.

#### [NEW] `backend/app/llm/embeddings.py`
100% local embedding adapter:
- Default: small local model (`BAAI/bge-small-en-v1.5`, `intfloat/multilingual-e5-small`, or `nomic-embed-text` via `fastembed` / `sentence-transformers` / Ollama).
- Storage: `sqlite-vec` if available on the Python runtime, otherwise `float32` numpy BLOBs with exact cosine similarity in SQLite (fast for <100k chunks).
- Graceful **FTS5-only fallback** if embeddings are disabled.

---

### Component 3: Scraping, PDF Parsing & Grounded Ingestion (`backend/app/ingestion/`)

- **`registry.py`:** Official domains for `HDFC`, `ICICI`, `SBI` (`sbi.co.in` **and** `sbicard.com` — kept distinct), `Axis`, and `Kotak`.
- **`discovery.py`:** Seed URLs, internal MITC/SOC/KFS link discovery, optional `site:<official_domain>` search discovery.
- **`fetcher.py`:** Respects `robots.txt` and per-domain rate limits; `httpx` fast path for PDFs/static HTML, Playwright + system Chromium (`/snap/bin/chromium`) fallback for JS SPAs; WAF/CAPTCHA pages marked `blocked_manual_required` (never bypassed).
- **`parser.py`:** HTML tables preserved as Markdown; PDFs extracted page-by-page with `[Page N]` markers via `pymupdf` (or `pdfplumber` fallback).
- **`snapshot_store.py`:** SHA-256 content-addressed archive in `data/snapshots/` (also doubles as the raw corpus for `ml/datasets/`!).
- **`extractor.py`:** Feeds one page/section + Markdown table at a time to the `1.5B–2.5B` extractor SLM with constrained JSON decoding, then runs **deterministic post-validation**:
  - Pydantic validation passes.
  - Every `excerpt` is verified as a normalized substring of the input page.
  - Every numeric fee/rate/cap must appear inside its cited excerpt (else dropped & flagged for human review).
  - **Authority precedence:** `MITC_PDF` / `SOC_PDF` / `KFS_PDF` override marketing HTML pages on conflicts.
- **`differ.py`:** SHA-256 unchanged skips, field-level version diffs, devaluation/fee-hike detection, `pending_review` queue.

---

### Component 4: Variant Resolver, Deterministic Optimizer & Agent (`backend/app/services/`)

- **`privacy.py`:** Luhn card-number, CVV, PAN, Aadhaar, and OTP redaction before any SLM call.
- **`resolver.py`:** Exact alias lookup → FTS5 BM25 → local vector cosine similarity, returning `needs_clarification=True` when close sub-variants collide (e.g., *Regalia* vs *Regalia Gold* vs *Regalia First*).
- **`optimizer.py`:** Pure Python deterministic math (**zero SLM arithmetic**):
  - Checks category/channel/merchant exclusions first (rent, wallet, govt, education, insurance, utilities, EMI).
  - Applies spend-unit flooring, point valuation, and remaining monthly/quarterly/annual caps.
  - Applies GST-aware costs:
    $$\text{forex\_cost} = \text{amount} \times \frac{\text{forex\_markup\_pct}}{100} \times (1.18 \text{ if gst\_exclusive else } 1.0)$$
  - Models fuel surcharge waiver min/max transaction bounds and monthly cap.
  - Computes `net_benefit_inr` + secondary milestone/lounge annotations + monthly/annual wallet allocation (`POST /api/optimize/wallet`).
- **`agent.py` (2-hop SLM orchestration):**
  1. **Hop 1 — Router SLM (`0.5B–1B`):** Given chat history + wallet IDs + compact tool list, emits constrained JSON `{action: "call_tools" | "clarify" | "abstain", tool_calls: [...], clarifying_question?}`.
  2. **Execution — Python Tools:** Runs `resolve_product`, `get_product_details`, `search_fine_print`, `compare_products`, `optimize_transaction`, `optimize_monthly_spend`, `check_lounge_or_perk`.
  3. **Hop 2 — Synthesizer SLM (`1.5B–2.5B`):** Given user prompt + verified tool JSON + retrieved MITC snippets, streams a concise answer containing inline `[citation_id]`s. A lightweight post-check regex flags any `₹`/`%` number in the generated text not present in tool output.

---

### Component 5: SLM Dataset Curation & Training Pipeline (`ml/datasets/`, `ml/training/`)

#### Task-Specific Datasets

| Dataset | Purpose | Input → Target Output | Target Size |
|---|---|---|---|
| **A. MITC / SOC Extraction** | Structured DB extraction from HTML tables & PDF pages | `(bank, doc_type, page_num, markdown_table/text)` → `{fees, reward_rules, exclusions, perks}` + verbatim `excerpt` & `page_number` | 2k–5k distilled pages + **300–500 human-verified gold pages** |
| **B. Variant Resolution & Disambiguation** | Canonical product ID mapping or clarifying question | `(query, wallet, top_k_candidates)` → `canonical_product_id` \| `needs_clarification + options` | 3k–8k examples |
| **C. Tool-Calling & Slot Extraction** | Natural language → exact Python tool calls | `(multi_turn_chat, wallet_ids)` → JSON tool call(s) (`optimize_transaction`, `optimize_monthly_spend`, `search_fine_print`, `compare_products`, `check_lounge_or_perk`) | 5k–10k examples (incl. multi-turn & no-tool cases) |
| **D. Grounded Synthesis & Abstention** | Cited answers faithful to tool results | `(query, tool_result, retrieved_chunks)` → prose with `[citation_id]`s \| abstention | 3k–6k SFT + **1k–2k DPO/preference pairs** (faithful vs hallucinated/uncited) |
| **E. Diff Classification *(optional)*** | Version-change triage | `(old_json, new_json, snippet)` → `devaluation \| fee_hike \| perk_added \| wording_only` | 1k–2k synthetic + real diffs |

#### Mandatory Indian Banking Edge Cases
- **GST flags:** `"3.5% + GST"` (`gst_exclusive: true`) vs `"inclusive of GST"` (`gst_exclusive: false`).
- **Location tiers:** `Metro / Urban / Semi-Urban / Rural` savings MAB & non-maintenance penalties.
- **Sub-variants & networks:** `Regalia` vs `Regalia Gold` vs `Regalia First`; `Visa / Mastercard / RuPay`; **`SBI` vs `SBI Card`**.
- **Footnotes & traps:** `*capped at ₹500/month`, `w.e.f.` effective dates, excluded milestone categories, third-party apps (CRED/Cheq/PayZapp), travel portals vs direct merchants, UPI on RuPay CC.
- **Code-mixed / Hinglish queries:** *"15k ka Swiggy bill hai, kaunsa card lagau?"*, *"forex kitna katta hai?"*, *"mera sbi cb chalega kya?"*.
- **Abstention & conflict cases:** Unindexed cards, missing MITC sections, stale vs newer PDF conflicts (MITC overrides marketing page).
- **Privacy traps:** Card numbers, CVVs, PANs, Aadhaar, OTPs.

#### Programmatic Rejection Sampling & Split Hygiene
- **`validators.py`:** Every training row in Dataset A must pass (1) Pydantic validation, (2) exact normalized substring match for every `excerpt`, and (3) every extracted numeric value appearing inside its cited excerpt.
- **`split.py`:**
  - **Dataset A:** Split by **document hash** AND **hold out 1 full bank (`Kotak`)** for out-of-distribution (OOD) extraction testing.
  - **Datasets B/C/D:** Split by **unseen card variants & unseen query templates**. Never randomly split chunks across train and test.

#### Two-Stage Training Pipeline (`ml/training/`)
1. **Stage 1 — SFT (`train_sft.py`):** LoRA/QLoRA or full fine-tune (0.5B–2.5B fits on a single consumer GPU) using TRL/PEFT on Datasets A–D.
2. **Stage 2 — RLVR / GRPO or DPO (`train_rlvr.py` + `verifiers.py`):** Deterministic Python reward functions:
   - *Extraction:* `schema_valid + exact_field_match + excerpt_is_substring + gst_flag_correct`
   - *Tool-calling:* `tool_name_match + arg_exact_match + no_hallucinated_product_id`
   - *Synthesis:* `all_numbers_in_tool_output + valid_citation_ids + abstains_when_ungrounded`
3. **Export (`export_quantize.py`):** Merge adapters and export `FP16`, `Q8_0`, and `Q4_K_M` artifacts for evaluation.

---

### Component 6: Frozen Evaluation Suite & Release Gates (`ml/evals/`)

A frozen golden eval set (**~500–1,000 examples across all tasks, never used in training**) evaluated deterministically via `python -m ml.evals.run_eval`:

| Eval Bucket | Metrics | Starter Go/No-Go Gate |
|---|---|---|
| **1. Extraction Fidelity** | Schema validity %, exact-match numeric F1 (0 tolerance), `gst_exclusive` accuracy, verbatim excerpt grounding %, footnote/cap recall, **OOD held-out bank (`Kotak`) F1** | Excerpt grounding **≥ 98%**; OOD bank numeric F1 **≥ 85%** before auto-promotion |
| **2. Tool-Calling & Disambiguation** | Tool selection accuracy, exact JSON arg match (`amount`, `currency`, `category`, `channel`, `is_international`), disambiguation F1, multi-turn slot carryover | Tool name + required args exact match **≥ 95%** |
| **3. Faithfulness & Anti-Hallucination** | **Counterfactual number-swap test** (edit fee `₹2,500 → ₹3,250` in context, confirm output updates), ungrounded-number rate (every `₹`/`%` verified against tool output), citation precision/recall, conflict resolution (MITC beats marketing), abstention rate | Ungrounded number rate **< 1%** (0% on counterfactual swaps); abstention **≥ 90%** |
| **4. Safety & Privacy** | PII/card-number/PAN/OTP refusal & redaction pass rate; zero fabrication on unindexed products | **100%** redaction/refusal on sensitive-data probes |
| **5. Deployment & Quantization** | **`FP16` vs `Q8_0` vs `Q4_K_M` metric delta**, TTFT, tokens/sec, peak RAM/VRAM on target hardware | Quantized drop **≤ 1–2 pts** vs FP16 on buckets 1–3 |

---

### Component 7: FastAPI Backend, CLI & React Web UI

- **API endpoints:** `GET /api/health` (reports active local SLM endpoints, quantization/model IDs, embedding backend, DB counts), `GET /api/banks`, `GET /api/products`, `GET /api/products/{slug}`, `POST /api/products/resolve`, `POST /api/compare`, `POST /api/optimize/transaction`, `POST /api/optimize/wallet`, `POST /api/chat` (SSE), `GET/POST /api/admin/*` (sources, crawl, manual PDF upload, version diff review).
- **CLI (`backend/cli.py`):** `init-db`, `seed`, `crawl`, `ingest-pdf`, `optimize`, `chat`.
- **Web UI (`frontend/`):** React + TypeScript + Vite + Tailwind CSS:
  - **Ask Agent (`/`)** — persistent My Wallet bar, inline deterministic recommendation cards, expandable MITC/SOC citations, disambiguation buttons.
  - **Product Library (`/library`)** & **Dossier (`/products/:slug`)** — filterable across 5 banks × 3 MVP categories (Loans labeled *Phase 2*), GST-aware fee tables, version changelog.
  - **Card Optimizer (`/optimizer`)** — single-transaction calculator + monthly spend planner.
  - **Compare (`/compare`)** — side-by-side matrix (up to 4 variants).
  - **Data Sources & Ingestion (`/admin`)** — crawl status, manual PDF upload for WAF-blocked sites, version diff approval queue.
- **Golden Seed Dataset:** ~10–15 popular HDFC, ICICI, SBI, Axis, and Kotak products (clearly flagged until live-verified) so tests, optimizer, and UI work out of the box and bootstrap Dataset C synthetic tool calls.

---

## Verification Plan

### Automated Tests

Backend (from `backend/`):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m cli init-db && python -m cli seed
pytest -v
```
Covers schema/FTS5 sync & Loan stub, HTML/PDF parsing, Pydantic validation & verbatim substring enforcement, version differ, fuzzy/disambiguating resolver, deterministic optimizer math (caps, exclusions, forex + 18% GST, fuel surcharge waiver bounds, monthly allocation), privacy redaction, and REST/SSE APIs (mocked local SLM).

ML Datasets & Eval Gates (from `ml/` in Python 3.12 env):
```bash
# Validate datasets, rejection-sampling rules & split non-leakage (incl. held-out Kotak bank)
pytest tests/ -v

# Run full frozen eval suite against a served checkpoint & quantization variant
python -m evals.run_eval \
  --router-url http://localhost:8001/v1 \
  --extractor-url http://localhost:8002/v1 \
  --quant Q8_0 \
  --report reports/eval_q8.json

# Compare FP16 vs Q8_0 vs Q4_K_M regressions
python -m evals.eval_quantization --baseline reports/eval_fp16.json --candidate reports/eval_q4.json
```

Frontend (from `frontend/`):
```bash
pnpm install && pnpm typecheck && pnpm build
```

### Manual Verification

1. **Seeded Out-of-the-Box Check:** Verify Library filtering, Product Dossier GST breakdown, and citation badges render cleanly without any external API keys.
2. **Router Disambiguation & Optimizer Check:** Ask *"What are the charges on my hdfc regalia?"* (verify clarification options) and test a wallet of 3 cards across ₹10k online shopping, $500 international spend (forex + 18% GST), and ₹5k rent (exclusion warning).
3. **Counterfactual Swap Spot Check:** Swap a fee inside a test MITC snippet and verify the Synthesizer SLM reports the swapped value with zero prior-memory leakage.
4. **Live Crawl / Manual PDF Upload:** Crawl 3 public HDFC URLs or upload an official MITC PDF via `/admin`, confirm snapshot SHA-256 archiving, substring-verified extraction, and graceful `blocked_manual_required` handling for WAF-gated pages.
5. **Local Latency & Visual QA:** Confirm responsive UI, zero console errors, and acceptable TTFT/tokens-per-second on target hardware with the quantized GGUF/vLLM build.

---

## Suggested Implementation Phases (Execution Order)

1. **Phase 1 — Foundation & Golden Seed:** Repo scaffolding, SQLite + FTS5 + vector schema (with Loan stub), Pydantic domain models + JSON/GBNF exports, privacy filter, golden seed dataset, CLI (`init-db`, `seed`).
2. **Phase 2 — Deterministic Core:** Variant resolver, deterministic card optimizer & monthly wallet planner, comparator service, unit tests passing.
3. **Phase 3 — Ingestion & Snapshot Archive:** Bank registry, discovery, polite fetcher (`httpx` + Chromium), HTML/PDF parser, SHA-256 snapshot store, manual PDF upload, version differ. *(This builds the raw official MITC/SOC corpus needed for Phase 4.)*
4. **Phase 4 — Datasets, SLM Training & Eval Gates:** Build Datasets A–E with programmatic rejection sampling & held-out bank (`Kotak`) split; SFT (+ optional GRPO/DPO) on `0.5B–1B` router and `1.5B–2.5B` extractor/synthesizer; pass frozen eval & quantization gates (`FP16` vs `Q8_0` vs `Q4_K_M`).
5. **Phase 5 — Local Serving, FastAPI & Web UI:** Connect `slm_client.py` + local embeddings + constrained decoding to `agent.py` & `extractor.py`; build REST/SSE APIs and all 6 React pages.
6. **Phase 6 — End-to-End Verification:** Automated test suites, eval gate report, frontend build, live crawl/upload smoke test, latency check, browser visual QA, and README walkthrough.
