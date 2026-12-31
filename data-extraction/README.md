# KnowMyBank — Stage 1: Data Extraction (Docker + Pinecone)

Standalone pipeline that fetches official Indian bank pages and MITC/SOC/KFS PDFs (or ingests manually downloaded files), normalizes tables and fine print, archives content-addressed SHA-256 snapshots locally, and stores **all vector embeddings in [Pinecone](https://www.pinecone.io/)**.

## Features
- **Top 5 Indian Banks registry** (`config/sources.yaml`): `HDFC`, `ICICI`, `SBI` (`sbi.bank.in` and `sbicard.com` tracked separately), `AXIS`, and `KOTAK`.
- **Polite fetching & anti-bot compliance**: Respects `robots.txt`, per-domain rate limiting, HTTP/2 retries, and optional **Playwright Chromium** fallback for empty JS SPA shells. Never bypasses CAPTCHAs/WAFs (marks them `blocked_manual_required`).
- **Table-preserving parsing**: HTML → GitHub-Flavored Markdown (`beautifulsoup4` + `markdownify`, `trafilatura` fallback); PDF → page-tagged Markdown with tables (`PyMuPDF`, `pdfplumber` fallback).
- **Normalization & Indian banking metadata**: Redacts accidental PII (Luhn card numbers, CVV, OTP, PAN, Aadhaar), preserves `₹`/`%`/footnotes, and tags `gst_exclusive_hint`, `location_tiers`, `card_networks`, `authority_score`, and `effective_date`.
- **Pinecone vector storage**: Serverless auto-creation (`PINECONE_AUTO_CREATE_INDEX=true`), flat metadata enforcement, idempotent document replacement (deletes stale vectors by `doc_id` before re-upserting), batched upserts, and semantic query CLI.
- **Pluggable embeddings**:
  - `fastembed` *(default)*: local CPU ONNX (`BAAI/bge-small-en-v1.5`, 384 dims) — zero PyTorch bloat.
  - `pinecone`: Pinecone hosted inference (`multilingual-e5-large`, 1024 dims).
  - `mock`: deterministic offline vectors strictly for unit tests.

## Quick Start (Docker)

### 1. Pull (or build) the standalone image
```bash
docker pull ghcr.io/anant-sharma/knowmybank:data-extraction
# Or build locally:
docker build -t ghcr.io/anant-sharma/knowmybank:data-extraction ./data-extraction
```
*(Optional: add `--build-arg PRELOAD_FASTEMBED=true` to bake the local embedding model into the image, or `--build-arg INSTALL_PLAYWRIGHT=false` for a smaller PDF/static-HTML-only image.)*

### 2. Configure environment
```bash
cp data-extraction/.env.example data-extraction/.env
# Fill in PINECONE_API_KEY and verify EMBEDDING_PROVIDER / EMBEDDING_DIMENSION
```

### 3. Run commands independently

> **Storage note:** Commands bind-mount a host `extracted-data/` folder (git-ignored) to `/data` inside the container, holding `manifest.sqlite3`, `snapshots/`, and `models/`. Always run `mkdir -p extracted-data` first and pass `--user "$(id -u):$(id -g)"` so Docker does not create a `root`-owned folder and files remain owned by your user across Linux/macOS hosts. `-e HOME=/tmp` ensures compatibility even with older pulled images.

List configured banks, official `.bank.in` domains, and sitemaps:
```bash
docker run --rm ghcr.io/anant-sharma/knowmybank:data-extraction list-sources
```

Discover & rank official product and MITC/SOC PDF URLs from sitemaps (supports `<sitemapindex>`, `robots.txt` lookup, and `<lastmod>`):
```bash
docker run --rm ghcr.io/anant-sharma/knowmybank:data-extraction \
  discover --bank HDFC --max-urls 20
```

Dry-run crawl (fetch, parse, snapshot & chunk to `extracted-data/` — no Pinecone key needed):
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$(pwd)/extracted-data:/data" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  crawl --bank HDFC --from-sitemaps --max-sitemap-urls 5 --dry-run
```

Full one-command extraction across all 5 banks (sitemaps + link discovery + snapshots + Pinecone upsert):
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  crawl --from-sitemaps --max-sitemap-urls 50 --follow-discovery --max-discovered 25
```

Full crawl + upsert embeddings to Pinecone (selected banks):
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  crawl --bank HDFC --bank SBI --follow-discovery --max-discovered 5
```

Ingest a manually downloaded official MITC/SOC PDF (ideal when a bank portal has a WAF):
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  -v "$(pwd)/pdfs:/pdfs:ro" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  ingest-file /pdfs/hdfc_regalia_gold_mitc.pdf \
    --bank HDFC \
    --category credit_card \
    --product-hint "Regalia Gold Credit Card" \
    --source-url "https://www.hdfc.bank.in/..."
```

Batch-ingest a directory of PDFs/HTMLs:
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  -v "$(pwd)/pdfs:/pdfs:ro" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  ingest-dir /pdfs --bank ICICI
```

Query Pinecone to verify indexed vectors:
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  query "forex markup fee GST on Regalia Gold" --bank HDFC --top-k 5
```

Check local manifest + Pinecone index stats:
```bash
mkdir -p extracted-data
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --env-file data-extraction/.env \
  -v "$(pwd)/extracted-data:/data" \
  ghcr.io/anant-sharma/knowmybank:data-extraction \
  stats --pinecone
```

## Notes on Embedding Dimension
- `EMBEDDING_PROVIDER=fastembed` with `BAAI/bge-small-en-v1.5` (or `intfloat/multilingual-e5-small`) uses **`EMBEDDING_DIMENSION=384`**.
- `EMBEDDING_PROVIDER=pinecone` with `multilingual-e5-large` uses **`EMBEDDING_DIMENSION=1024`**.
- `PineconeStore` checks index dimensions before upserting and raises a clear error if there is a mismatch.
