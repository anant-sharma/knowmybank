"""Typer CLI entrypoint for the standalone KnowMyBank data-extraction container."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from data_extraction.config import Settings
from data_extraction.embeddings import build_embedding_provider
from data_extraction.models import ProductCategory, SourceType
from data_extraction.pinecone_store import PineconeStore
from data_extraction.pipeline import ExtractionPipeline
from data_extraction.registry import get_bank

app = typer.Typer(
    name="kmb-extract",
    help="KnowMyBank Stage 1: Scrape/parse official Indian bank docs and upsert vectors to Pinecone.",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _print_summaries(summaries: list) -> None:
    table = Table(title="Ingestion Results")
    table.add_column("Bank", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Pages", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Vectors", justify="right")
    table.add_column("Links", justify="right")
    table.add_column("Source")
    for s in summaries:
        table.add_row(
            s.bank_code,
            s.crawl_status.value,
            str(s.pages_parsed),
            str(s.chunks_created),
            str(s.vectors_upserted),
            str(s.discovered_links_count),
            s.source + (f" [red]({s.error})[/red]" if s.error else ""),
        )
    console.print(table)


@app.command("crawl")
def crawl(
    bank: list[str] = typer.Option(
        None, "--bank", "-b", help="Bank code(s) to crawl (HDFC, ICICI, SBI, AXIS, KOTAK). Defaults to all."
    ),
    from_sitemaps: bool = typer.Option(
        False, "--from-sitemaps", help="Also discover URLs from configured bank sitemap.xml / sitemap-index.xml files."
    ),
    max_sitemap_urls: int = typer.Option(
        20, "--max-sitemap-urls", help="Max discovered sitemap URLs to add per bank when --from-sitemaps is set."
    ),
    follow_discovery: bool = typer.Option(
        False, "--follow-discovery", help="Also fetch same-domain MITC/SOC/KFS links discovered on seed pages."
    ),
    max_discovered: int = typer.Option(
        10, "--max-discovered", help="Max discovered links to follow per bank."
    ),
    max_urls: int | None = typer.Option(
        None, "--max-urls", help="Limit total URLs crawled per bank."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Archive and chunk locally without embedding or upserting to Pinecone."
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-process and re-upsert even if SHA-256 hash is unchanged."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Crawl configured official bank URLs and upsert normalized chunks into Pinecone."""
    _configure_logging(verbose)
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    summaries = asyncio.run(
        pipeline.crawl_banks(
            bank_codes=bank or None,
            follow_discovery=follow_discovery,
            use_sitemaps=from_sitemaps,
            max_sitemap_urls=max_sitemap_urls,
            max_discovered_per_bank=max_discovered,
            max_urls_per_bank=max_urls,
            dry_run=dry_run,
            force=force,
        )
    )
    _print_summaries(summaries)


@app.command("discover")
def discover(
    bank: list[str] = typer.Option(
        None, "--bank", "-b", help="Bank code(s) to discover from sitemaps. Defaults to all."
    ),
    max_urls: int = typer.Option(
        50, "--max-urls", help="Max ranked URLs to return per bank."
    ),
    max_child_sitemaps: int = typer.Option(
        15, "--max-child-sitemaps", help="Max child sitemaps to expand from a <sitemapindex>."
    ),
    use_robots: bool = typer.Option(
        False, "--use-robots", help="Also discover Sitemap: URLs declared in robots.txt."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print JSON output."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Discover and rank official bank product/MITC/SOC URLs from sitemaps (no Pinecone writes)."""
    _configure_logging(verbose)
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    targets = (
        [get_bank(pipeline.registry, code) for code in bank]
        if bank
        else list(pipeline.registry.banks)
    )

    async def _run() -> dict[str, list]:
        out: dict[str, list] = {}
        for b in targets:
            out[b.code] = await pipeline.discover_from_sitemaps(
                b,
                max_urls=max_urls,
                max_child_sitemaps=max_child_sitemaps,
                use_robots=use_robots,
            )
        return out

    results = asyncio.run(_run())
    if as_json:
        payload = {
            code: [e.model_dump(mode="json") for e in entries]
            for code, entries in results.items()
        }
        console.print_json(json.dumps(payload))
        return

    table = Table(title="Sitemap Discovery Results")
    table.add_column("Bank", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Category")
    table.add_column("Auth", justify="right")
    table.add_column("LastMod")
    table.add_column("URL")
    for code, entries in results.items():
        for entry in entries:
            table.add_row(
                code,
                entry.source_type.value,
                entry.product_category.value,
                str(entry.authority_score),
                entry.lastmod or "-",
                entry.url,
            )
    console.print(table)


@app.command("ingest-file")
def ingest_file(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Local PDF or HTML file."),
    bank: str = typer.Option(..., "--bank", "-b", help="Bank code (HDFC, ICICI, SBI, AXIS, KOTAK)."),
    category: ProductCategory | None = typer.Option(None, "--category", "-c"),
    source_type: SourceType | None = typer.Option(None, "--source-type"),
    product_hint: str | None = typer.Option(None, "--product-hint"),
    source_url: str | None = typer.Option(None, "--source-url", help="Original official URL if known."),
    dry_run: bool = typer.Option(False, "--dry-run"),
    force: bool = typer.Option(False, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Ingest a manually downloaded official PDF/HTML file (recommended for WAF-blocked sites)."""
    _configure_logging(verbose)
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    summary = pipeline.ingest_file(
        path,
        bank_code=bank,
        product_category=category,
        source_type=source_type,
        product_hint=product_hint,
        source_url=source_url,
        dry_run=dry_run,
        force=force,
    )
    _print_summaries([summary])


@app.command("ingest-dir")
def ingest_dir(
    directory: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder containing PDFs/HTMLs."),
    bank: str = typer.Option(..., "--bank", "-b", help="Bank code (HDFC, ICICI, SBI, AXIS, KOTAK)."),
    category: ProductCategory | None = typer.Option(None, "--category", "-c"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    force: bool = typer.Option(False, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Batch-ingest all .pdf, .html, and .htm files inside a directory."""
    _configure_logging(verbose)
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".html", ".htm"}
    )
    if not files:
        console.print(f"[yellow]No PDF/HTML files found in {directory}[/yellow]")
        raise typer.Exit(code=0)

    summaries = [
        pipeline.ingest_file(
            fp,
            bank_code=bank,
            product_category=category,
            dry_run=dry_run,
            force=force,
        )
        for fp in files
    ]
    _print_summaries(summaries)


@app.command("query")
def query(
    text: str = typer.Argument(..., help="Natural-language search query."),
    bank: str | None = typer.Option(None, "--bank", "-b", help="Optional bank code filter."),
    category: ProductCategory | None = typer.Option(None, "--category", "-c"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Semantic search against the Pinecone index to verify indexed banking chunks."""
    _configure_logging(verbose)
    settings = Settings()
    embedder = build_embedding_provider(settings)
    store = PineconeStore(settings)

    q_vec = embedder.embed_texts([text], input_type="query")[0]
    filters: dict[str, object] = {}
    if bank:
        filters["bank_code"] = {"$eq": bank.upper()}
    if category:
        filters["product_category"] = {"$eq": category.value}

    matches = store.query(q_vec, top_k=top_k, filter_dict=filters or None)
    for idx, match in enumerate(matches, start=1):
        meta = match.get("metadata", {}) or {}
        console.print(
            f"\n[bold cyan]{idx}. score={match.get('score', 0):.4f}[/bold cyan] "
            f"[{meta.get('bank_code', '?')} | {meta.get('source_type', '?')} | p.{meta.get('page_number', '?')}]"
        )
        console.print(f"[dim]{meta.get('source_url', '')}[/dim]")
        snippet = str(meta.get("text", ""))[:500]
        console.print(snippet)


@app.command("stats")
def stats(
    check_pinecone: bool = typer.Option(False, "--pinecone", help="Also query Pinecone index stats."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Display local snapshot manifest statistics and optionally Pinecone index stats."""
    _configure_logging(verbose)
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    payload: dict[str, object] = {"manifest": pipeline.snapshots.stats()}
    if check_pinecone:
        payload["pinecone"] = PineconeStore(settings).describe_stats()
    console.print_json(json.dumps(payload, default=str))


@app.command("list-sources")
def list_sources() -> None:
    """List configured Indian banks and official seed URLs."""
    settings = Settings()
    pipeline = ExtractionPipeline(settings)
    table = Table(title="Configured Official Sources")
    table.add_column("Bank", style="cyan")
    table.add_column("Domains")
    table.add_column("Sitemaps", justify="right")
    table.add_column("Seeds", justify="right")
    for b in pipeline.registry.banks:
        table.add_row(
            b.code,
            ", ".join(b.official_domains),
            str(len(b.sitemaps)),
            str(len(b.seed_sources)),
        )
    console.print(table)
