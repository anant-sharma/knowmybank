"""End-to-end orchestrator: fetch/load -> parse -> snapshot -> normalize/chunk -> embed -> Pinecone."""

from __future__ import annotations

import logging
from pathlib import Path

from data_extraction.config import Settings
from data_extraction.discovery import (
    extract_robots_sitemaps,
    extract_sitemap_entries,
    is_excluded_url,
    is_sitemap_index,
    parse_sitemap_index,
    sitemap_entries_to_seed_sources,
    urls_to_seed_sources,
)
from data_extraction.embeddings import EmbeddingProvider, build_embedding_provider
from data_extraction.fetcher import PoliteFetcher
from data_extraction.models import (
    BankConfig,
    CrawlStatus,
    IngestionSummary,
    ParsedDocument,
    ProductCategory,
    SeedSource,
    SitemapEntry,
    SourceType,
)
from data_extraction.normalizer import chunk_document
from data_extraction.parser import (
    PdfLimitExceeded,
    compute_sha256,
    parse_html_document,
    parse_pdf_document,
)
from data_extraction.pinecone_store import PineconeStore
from data_extraction.registry import (
    canonicalize_url,
    compute_doc_id,
    get_bank,
    infer_product_category,
    infer_source_type,
    is_official_url,
    load_registry,
)
from data_extraction.snapshot_store import SnapshotStore

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    """Independent Stage-1 pipeline archiving raw snapshots and indexing vectors in Pinecone."""

    def __init__(
        self,
        settings: Settings,
        *,
        fetcher: PoliteFetcher | None = None,
        snapshot_store: SnapshotStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        pinecone_store: PineconeStore | None = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self.registry = load_registry(settings.sources_config_path)
        self.fetcher = fetcher or PoliteFetcher(settings)
        self.snapshots = snapshot_store or SnapshotStore(
            settings.snapshot_dir, settings.manifest_db_path
        )
        self._embedder = embedding_provider
        self._pinecone = pinecone_store

    @property
    def embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = build_embedding_provider(self.settings)
        return self._embedder

    @property
    def pinecone(self) -> PineconeStore:
        if self._pinecone is None:
            self._pinecone = PineconeStore(self.settings)
        return self._pinecone

    def _index_parsed_document(
        self,
        doc: ParsedDocument,
        raw_bytes: bytes,
        *,
        dry_run: bool,
        force: bool,
    ) -> IngestionSummary:
        if not force and not dry_run and self.snapshots.is_unchanged(doc.doc_id, doc.content_sha256):
            logger.info("Unchanged document skipped: %s (%s)", doc.doc_id, doc.source_url)
            self.snapshots.record_status(
                doc_id=doc.doc_id,
                bank_code=doc.bank_code,
                source_url=doc.source_url,
                source_type=doc.source_type.value,
                product_category=doc.product_category.value,
                crawl_status=CrawlStatus.UNCHANGED,
                content_sha256=doc.content_sha256,
            )
            return IngestionSummary(
                source=doc.source_url,
                bank_code=doc.bank_code,
                doc_id=doc.doc_id,
                crawl_status=CrawlStatus.UNCHANGED,
                content_sha256=doc.content_sha256,
                pages_parsed=len(doc.pages),
                discovered_links_count=len(doc.discovered_links),
                dry_run=dry_run,
            )

        existing_doc = self.snapshots.get_document(doc.doc_id)
        has_prior_vectors = bool(existing_doc and existing_doc.get("vectors_upserted", 0) > 0)

        snapshot_path = self.snapshots.save_snapshot(doc, raw_bytes)
        chunks = chunk_document(
            doc,
            max_chars=self.settings.chunk_max_chars,
            overlap_chars=self.settings.chunk_overlap_chars,
            min_chars=self.settings.chunk_min_chars,
        )

        vectors_upserted = 0
        if chunks and not dry_run:
            texts = [c.text for c in chunks]
            embeddings = self.embedder.embed_texts(texts, input_type="passage")
            vectors_upserted = self.pinecone.upsert_chunks(
                chunks,
                embeddings,
                replace_doc_id=doc.doc_id if has_prior_vectors else None,
            )

        status = CrawlStatus.INGESTED_LOCAL if doc.source_url.startswith("file://") else CrawlStatus.FETCHED
        self.snapshots.record_status(
            doc_id=doc.doc_id,
            bank_code=doc.bank_code,
            source_url=doc.source_url,
            source_type=doc.source_type.value,
            product_category=doc.product_category.value,
            crawl_status=status,
            content_sha256=doc.content_sha256,
            pages_parsed=len(doc.pages),
            chunks_created=len(chunks),
            vectors_upserted=vectors_upserted,
            snapshot_path=str(snapshot_path),
            effective_date=doc.effective_date,
        )

        return IngestionSummary(
            source=doc.source_url,
            bank_code=doc.bank_code,
            doc_id=doc.doc_id,
            crawl_status=status,
            content_sha256=doc.content_sha256,
            pages_parsed=len(doc.pages),
            chunks_created=len(chunks),
            vectors_upserted=vectors_upserted,
            discovered_links_count=len(doc.discovered_links),
            snapshot_path=str(snapshot_path),
            dry_run=dry_run,
        )

    async def ingest_url(
        self,
        bank: BankConfig,
        seed: SeedSource,
        *,
        dry_run: bool = False,
        force: bool = False,
    ) -> tuple[IngestionSummary, list[str]]:
        """Fetch, parse, archive, normalize, embed, and upsert a single official URL."""
        url = canonicalize_url(seed.url)
        if not is_official_url(url, bank):
            return (
                IngestionSummary(
                    source=url,
                    bank_code=bank.code,
                    crawl_status=CrawlStatus.FAILED,
                    error=f"URL is outside official domains for {bank.code}: {bank.official_domains}",
                    dry_run=dry_run,
                ),
                [],
            )

        doc_id = compute_doc_id(bank.code, url)
        if is_excluded_url(url, self.registry.sitemap_exclude_patterns):
            logger.info("Skipping excluded URL: %s", url)
            return (
                IngestionSummary(
                    source=url,
                    bank_code=bank.code,
                    doc_id=doc_id,
                    crawl_status=CrawlStatus.SKIPPED,
                    error="Matched exclusion pattern",
                    dry_run=dry_run,
                ),
                [],
            )

        fetch = await self.fetcher.fetch(url)

        if fetch.crawl_status != CrawlStatus.FETCHED:
            self.snapshots.record_status(
                doc_id=doc_id,
                bank_code=bank.code,
                source_url=url,
                source_type=seed.source_type.value,
                product_category=seed.product_category.value,
                crawl_status=fetch.crawl_status,
                error=fetch.error,
            )
            return (
                IngestionSummary(
                    source=url,
                    bank_code=bank.code,
                    doc_id=doc_id,
                    crawl_status=fetch.crawl_status,
                    error=fetch.error,
                    dry_run=dry_run,
                ),
                [],
            )

        final_url = canonicalize_url(fetch.final_url) if fetch.final_url else url
        effective_url = final_url if is_official_url(final_url, bank) else url
        effective_doc_id = compute_doc_id(bank.code, effective_url)

        if effective_url != url and is_excluded_url(
            effective_url, self.registry.sitemap_exclude_patterns
        ):
            logger.info("Skipping redirected excluded URL: %s -> %s", url, effective_url)
            self.snapshots.record_status(
                doc_id=doc_id,
                bank_code=bank.code,
                source_url=url,
                source_type=seed.source_type.value,
                product_category=seed.product_category.value,
                crawl_status=CrawlStatus.SKIPPED,
                error=f"Redirected to excluded URL: {effective_url}",
            )
            return (
                IngestionSummary(
                    source=effective_url,
                    bank_code=bank.code,
                    doc_id=effective_doc_id,
                    crawl_status=CrawlStatus.SKIPPED,
                    error=f"Redirected to excluded URL: {effective_url}",
                    dry_run=dry_run,
                ),
                [],
            )

        sha = compute_sha256(fetch.raw_bytes)
        if not force and not dry_run and self.snapshots.is_unchanged(effective_doc_id, sha):
            if effective_url != url:
                logger.info("Redirected duplicate skipped: %s -> %s", url, effective_url)
            self.snapshots.record_status(
                doc_id=effective_doc_id,
                bank_code=bank.code,
                source_url=effective_url,
                source_type=seed.source_type.value,
                product_category=seed.product_category.value,
                crawl_status=CrawlStatus.UNCHANGED,
                content_sha256=sha,
            )
            return (
                IngestionSummary(
                    source=effective_url,
                    bank_code=bank.code,
                    doc_id=effective_doc_id,
                    crawl_status=CrawlStatus.UNCHANGED,
                    content_sha256=sha,
                    dry_run=dry_run,
                ),
                [],
            )

        if not force and not dry_run:
            existing_dup = self.snapshots.find_indexed_by_sha256(bank.code, sha)
            if existing_dup and existing_dup["doc_id"] != effective_doc_id:
                logger.info(
                    "Duplicate content skipped: %s matches %s (%s)",
                    effective_url,
                    existing_dup["doc_id"],
                    existing_dup["source_url"],
                )
                return (
                    IngestionSummary(
                        source=effective_url,
                        bank_code=bank.code,
                        doc_id=existing_dup["doc_id"],
                        crawl_status=CrawlStatus.UNCHANGED,
                        content_sha256=sha,
                        dry_run=dry_run,
                    ),
                    [],
                )

        is_pdf = (
            "application/pdf" in fetch.content_type.lower()
            or fetch.raw_bytes[:5] == b"%PDF-"
            or effective_url.lower().split("?")[0].endswith(".pdf")
        )
        inferred_type = infer_source_type(
            effective_url,
            content_type="application/pdf" if is_pdf else fetch.content_type,
            fallback=seed.source_type,
        )
        category = (
            seed.product_category
            if seed.product_category != ProductCategory.GENERAL
            else infer_product_category(effective_url)
        )

        if is_pdf:
            try:
                doc = parse_pdf_document(
                    fetch.raw_bytes,
                    doc_id=effective_doc_id,
                    bank=bank,
                    source_url=effective_url,
                    source_type=inferred_type,
                    product_category=category,
                    product_hint=seed.product_hint,
                    fetched_at=fetch.fetched_at,
                    max_pages=self.settings.max_pdf_pages,
                    max_parse_seconds=self.settings.max_pdf_parse_seconds,
                )
            except PdfLimitExceeded as exc:
                logger.warning("Skipping oversized/slow PDF %s: %s", effective_url, exc)
                self.snapshots.record_status(
                    doc_id=effective_doc_id,
                    bank_code=bank.code,
                    source_url=effective_url,
                    source_type=inferred_type.value,
                    product_category=category.value,
                    crawl_status=CrawlStatus.SKIPPED,
                    content_sha256=sha,
                    error=str(exc),
                )
                return (
                    IngestionSummary(
                        source=effective_url,
                        bank_code=bank.code,
                        doc_id=effective_doc_id,
                        crawl_status=CrawlStatus.SKIPPED,
                        content_sha256=sha,
                        error=str(exc),
                        dry_run=dry_run,
                    ),
                    [],
                )
        else:
            doc = parse_html_document(
                fetch.raw_bytes,
                doc_id=effective_doc_id,
                bank=bank,
                source_url=effective_url,
                source_type=inferred_type,
                product_category=category,
                discovery_keywords=self.registry.discovery_keywords,
                exclude_patterns=self.registry.sitemap_exclude_patterns,
                product_hint=seed.product_hint,
                mime_type=fetch.content_type or "text/html",
                fetch_method=fetch.fetch_method,
                fetched_at=fetch.fetched_at,
            )

        summary = self._index_parsed_document(doc, fetch.raw_bytes, dry_run=dry_run, force=force)
        return summary, doc.discovered_links

    def ingest_file(
        self,
        file_path: Path,
        *,
        bank_code: str,
        product_category: ProductCategory | None = None,
        source_type: SourceType | None = None,
        product_hint: str | None = None,
        source_url: str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> IngestionSummary:
        """Ingest a manually downloaded official PDF or HTML file (ideal for WAF-blocked banks)."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        bank = get_bank(self.registry, bank_code)
        raw_bytes = file_path.read_bytes()
        resolved = file_path.resolve()
        canonical_source = canonicalize_url(source_url) if source_url else resolved.as_uri()
        doc_id = compute_doc_id(bank.code, canonical_source)

        is_pdf = file_path.suffix.lower() == ".pdf" or raw_bytes[:5] == b"%PDF-"
        inferred_type = source_type or infer_source_type(
            file_path.name,
            content_type="application/pdf" if is_pdf else "text/html",
            fallback=SourceType.MANUAL_PDF if is_pdf else SourceType.MANUAL_HTML,
        )
        inferred_cat = product_category or infer_product_category(file_path.name)

        if is_pdf:
            doc = parse_pdf_document(
                raw_bytes,
                doc_id=doc_id,
                bank=bank,
                source_url=canonical_source,
                source_type=inferred_type,
                product_category=inferred_cat,
                product_hint=product_hint,
                max_pages=self.settings.max_pdf_pages,
                max_parse_seconds=self.settings.max_pdf_parse_seconds,
            )
        else:
            doc = parse_html_document(
                raw_bytes,
                doc_id=doc_id,
                bank=bank,
                source_url=canonical_source,
                source_type=inferred_type,
                product_category=inferred_cat,
                discovery_keywords=self.registry.discovery_keywords,
                exclude_patterns=self.registry.sitemap_exclude_patterns,
                product_hint=product_hint,
            )

        return self._index_parsed_document(doc, raw_bytes, dry_run=dry_run, force=force)

    async def discover_from_sitemaps(
        self,
        bank: BankConfig,
        *,
        max_urls: int = 100,
        max_child_sitemaps: int = 15,
        use_robots: bool = False,
    ) -> list[SitemapEntry]:
        """Discover official banking URLs from configured sitemaps (supports <sitemapindex>)."""
        sitemap_urls: list[str] = list(bank.sitemaps)
        if use_robots:
            seen_origins: set[str] = set()
            for domain in bank.official_domains:
                base = domain if domain.startswith("www.") else f"www.{domain}"
                # Check direct domain and www only once per base domain
                bare = domain.removeprefix("www.")
                if bare in seen_origins:
                    continue
                seen_origins.add(bare)
                robots_res = await self.fetcher.fetch(f"https://{base}/robots.txt")
                if robots_res.crawl_status == CrawlStatus.FETCHED and robots_res.raw_bytes:
                    for found in extract_robots_sitemaps(
                        robots_res.raw_bytes.decode("utf-8", errors="ignore"), bank
                    ):
                        if found not in sitemap_urls:
                            sitemap_urls.append(found)

        queue: list[tuple[str, int]] = [(u, 0) for u in sitemap_urls]
        visited_sitemaps: set[str] = set()
        collected: dict[str, SitemapEntry] = {}
        child_count = 0

        while queue and len(collected) < max_urls:
            sm_url, depth = queue.pop(0)
            canon = canonicalize_url(sm_url)
            if canon in visited_sitemaps or not is_official_url(canon, bank):
                continue
            visited_sitemaps.add(canon)

            res = await self.fetcher.fetch(canon)
            if res.crawl_status != CrawlStatus.FETCHED or not res.raw_bytes:
                logger.warning(
                    "Sitemap fetch skipped (%s) for %s: %s",
                    res.crawl_status.value,
                    canon,
                    res.error or "",
                )
                continue

            if is_sitemap_index(res.raw_bytes) and depth == 0:
                children = parse_sitemap_index(
                    res.raw_bytes,
                    bank,
                    exclude_patterns=self.registry.sitemap_exclude_patterns,
                    max_sitemaps=max_child_sitemaps,
                )
                for child in children:
                    if child not in visited_sitemaps and child_count < max_child_sitemaps:
                        queue.append((child, depth + 1))
                        child_count += 1
                continue

            entries = extract_sitemap_entries(
                res.raw_bytes,
                bank,
                self.registry.discovery_keywords,
                include_patterns=self.registry.sitemap_include_patterns,
                exclude_patterns=self.registry.sitemap_exclude_patterns,
                max_urls=5000,
            )
            for entry in entries:
                existing = collected.get(entry.url)
                if existing is None or (entry.lastmod and not existing.lastmod):
                    collected[entry.url] = entry

        # Sort highest-authority docs (MITC/SOC/KFS PDFs) first, then by most recent lastmod
        ranked = sorted(
            collected.values(),
            key=lambda e: (e.authority_score, e.lastmod or ""),
            reverse=True,
        )
        return ranked[:max_urls]

    async def crawl_banks(
        self,
        *,
        bank_codes: list[str] | None = None,
        follow_discovery: bool = False,
        use_sitemaps: bool = False,
        max_sitemap_urls: int = 20,
        max_discovered_per_bank: int = 10,
        max_urls_per_bank: int | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> list[IngestionSummary]:
        """Crawl configured seed URLs and/or sitemaps (plus optional MITC/SOC link discovery)."""
        targets = (
            [get_bank(self.registry, code) for code in bank_codes]
            if bank_codes
            else list(self.registry.banks)
        )
        summaries: list[IngestionSummary] = []

        for bank in targets:
            seeds = list(bank.seed_sources)
            if use_sitemaps:
                sm_entries = await self.discover_from_sitemaps(
                    bank, max_urls=max_sitemap_urls
                )
                sm_seeds = sitemap_entries_to_seed_sources(sm_entries)
                existing_urls = {canonicalize_url(s.url) for s in seeds}
                for sm_seed in sm_seeds:
                    if canonicalize_url(sm_seed.url) not in existing_urls:
                        seeds.append(sm_seed)
                        existing_urls.add(canonicalize_url(sm_seed.url))
            if max_urls_per_bank is not None:
                seeds = seeds[:max_urls_per_bank]
            seen_urls = {canonicalize_url(s.url) for s in seeds}
            discovered_queue: list[SeedSource] = []

            for seed in seeds:
                summary, found_links = await self.ingest_url(
                    bank, seed, dry_run=dry_run, force=force
                )
                summaries.append(summary)
                if follow_discovery and len(discovered_queue) < max_discovered_per_bank:
                    for link in found_links:
                        if link in seen_urls:
                            continue
                        seen_urls.add(link)
                        new_seed = urls_to_seed_sources(
                            [link], default_category=seed.product_category
                        )[0]
                        discovered_queue.append(new_seed)
                        if len(discovered_queue) >= max_discovered_per_bank:
                            break

            for dseed in discovered_queue:
                summary, _ = await self.ingest_url(bank, dseed, dry_run=dry_run, force=force)
                summaries.append(summary)

        return summaries
