from pathlib import Path

from data_extraction.config import Settings
from data_extraction.embeddings import MockEmbeddingProvider
from data_extraction.models import CrawlStatus, FetchResult, ProductCategory, SeedSource, SourceType
from data_extraction.pipeline import ExtractionPipeline

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "sources.yaml"


class RecordingPineconeStore:
    def __init__(self) -> None:
        self.calls: list[tuple[str | None, int]] = []

    def upsert_chunks(self, chunks, embeddings, *, replace_doc_id=None) -> int:
        self.calls.append((replace_doc_id, len(chunks)))
        return len(chunks)


class BlockedFetcher:
    async def fetch(self, url: str) -> FetchResult:
        return FetchResult(
            url=url,
            final_url=url,
            status_code=403,
            crawl_status=CrawlStatus.BLOCKED_MANUAL_REQUIRED,
            error="Cloudflare challenge detected",
        )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        DATA_DIR=tmp_path,
        SNAPSHOT_DIR=tmp_path / "snapshots",
        MANIFEST_DB_PATH=tmp_path / "manifest.sqlite3",
        SOURCES_CONFIG_PATH=CONFIG_PATH,
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSION=32,
        CHUNK_MIN_CHARS=20,
    )


def test_pipeline_ingest_file_idempotent_and_force(tmp_path: Path) -> None:
    sample_html = tmp_path / "hdfc_regalia_mitc.html"
    sample_html.write_text(
        "<html><body><h1>Regalia Gold MITC</h1>"
        "<p>Annual Fee is Rs. 2,500 + GST. Forex markup is 2% + GST.</p></body></html>",
        encoding="utf-8",
    )

    recorder = RecordingPineconeStore()
    pipeline = ExtractionPipeline(
        _settings(tmp_path),
        embedding_provider=MockEmbeddingProvider(dimension=32),
        pinecone_store=recorder,
    )

    first = pipeline.ingest_file(
        sample_html,
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
    )
    assert first.crawl_status == CrawlStatus.INGESTED_LOCAL
    assert first.chunks_created == 1
    assert first.vectors_upserted == 1
    assert first.snapshot_path is not None
    assert (Path(first.snapshot_path) / "parsed.md").exists()
    # First-time ingest must not trigger a delete in Pinecone
    assert recorder.calls[0][0] is None

    # Second run with same file should skip unchanged
    second = pipeline.ingest_file(
        sample_html,
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
    )
    assert second.crawl_status == CrawlStatus.UNCHANGED
    assert len(recorder.calls) == 1

    # Forced run re-upserts and replaces previous vectors
    third = pipeline.ingest_file(
        sample_html,
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
        force=True,
    )
    assert third.vectors_upserted == 1
    assert len(recorder.calls) == 2
    assert recorder.calls[1][0] == first.doc_id

    # Updated content replaces previously indexed vectors
    sample_html.write_text(
        "<html><body><h1>Regalia Gold MITC</h1>"
        "<p>Annual Fee is Rs. 3,000 + GST. Forex markup is 2% + GST.</p></body></html>",
        encoding="utf-8",
    )
    fourth = pipeline.ingest_file(
        sample_html,
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
    )
    assert fourth.crawl_status == CrawlStatus.INGESTED_LOCAL
    assert fourth.vectors_upserted == 1
    assert len(recorder.calls) == 3
    assert recorder.calls[2][0] == first.doc_id


async def test_pipeline_marks_waf_block_without_bypass(tmp_path: Path) -> None:
    recorder = RecordingPineconeStore()
    pipeline = ExtractionPipeline(
        _settings(tmp_path),
        fetcher=BlockedFetcher(),
        embedding_provider=MockEmbeddingProvider(dimension=32),
        pinecone_store=recorder,
    )
    bank = pipeline.registry.banks[0]
    seed = SeedSource(
        url="https://www.hdfc.bank.in/credit-cards",
        source_type=SourceType.PRODUCT_HTML,
        product_category=ProductCategory.CREDIT_CARD,
    )
    summary, discovered = await pipeline.ingest_url(bank, seed)
    assert summary.crawl_status == CrawlStatus.BLOCKED_MANUAL_REQUIRED
    assert discovered == []
    assert recorder.calls == []
    assert pipeline.snapshots.stats()["by_status"]["blocked_manual_required"] == 1


def test_pipeline_skips_delete_when_prior_record_has_no_vectors(tmp_path: Path) -> None:
    sample_html = tmp_path / "hdfc_blocked_then_uploaded.html"
    sample_html.write_text(
        "<html><body><h1>Millennia MITC</h1>"
        "<p>Annual Fee is Rs. 1,000 + GST. Interest rate is 3.6% per month.</p></body></html>",
        encoding="utf-8",
    )

    recorder = RecordingPineconeStore()
    pipeline = ExtractionPipeline(
        _settings(tmp_path),
        embedding_provider=MockEmbeddingProvider(dimension=32),
        pinecone_store=recorder,
    )
    from data_extraction.registry import compute_doc_id

    doc_id = compute_doc_id("HDFC", f"file://{sample_html.resolve()}")
    pipeline.snapshots.record_status(
        doc_id=doc_id,
        bank_code="HDFC",
        source_url=f"file://{sample_html.resolve()}",
        source_type=SourceType.MITC_PDF.value,
        product_category=ProductCategory.CREDIT_CARD.value,
        crawl_status=CrawlStatus.BLOCKED_MANUAL_REQUIRED,
        vectors_upserted=0,
    )

    result = pipeline.ingest_file(
        sample_html,
        bank_code="HDFC",
        product_category=ProductCategory.CREDIT_CARD,
    )
    assert result.vectors_upserted == 1
    assert len(recorder.calls) == 1
    assert recorder.calls[0][0] is None
