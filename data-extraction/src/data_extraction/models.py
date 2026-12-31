"""Core Pydantic v2 data models shared across extraction, normalization, and Pinecone."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    MITC_PDF = "mitc_pdf"
    SOC_PDF = "soc_pdf"
    KFS_PDF = "kfs_pdf"
    OFFICIAL_TERMS_HTML = "official_terms_html"
    PRODUCT_HTML = "product_html"
    DISCOVERY_HTML = "discovery_html"
    MANUAL_PDF = "manual_pdf"
    MANUAL_HTML = "manual_html"


AUTHORITY_PRECEDENCE: dict[SourceType, int] = {
    SourceType.MITC_PDF: 100,
    SourceType.SOC_PDF: 95,
    SourceType.KFS_PDF: 90,
    SourceType.MANUAL_PDF: 90,
    SourceType.OFFICIAL_TERMS_HTML: 70,
    SourceType.MANUAL_HTML: 65,
    SourceType.PRODUCT_HTML: 50,
    SourceType.DISCOVERY_HTML: 30,
}


class ProductCategory(str, Enum):
    CREDIT_CARD = "credit_card"
    SAVINGS_ACCOUNT = "savings_account"
    DEBIT_CARD = "debit_card"
    LOAN = "loan"
    GENERAL = "general"


class CrawlStatus(str, Enum):
    FETCHED = "fetched"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"
    BLOCKED_MANUAL_REQUIRED = "blocked_manual_required"
    ROBOTS_DISALLOWED = "robots_disallowed"
    FAILED = "failed"
    INGESTED_LOCAL = "ingested_local"


class SeedSource(BaseModel):
    url: str
    source_type: SourceType = SourceType.PRODUCT_HTML
    product_category: ProductCategory = ProductCategory.GENERAL
    product_hint: str | None = None
    label: str | None = None


class SitemapEntry(BaseModel):
    url: str
    lastmod: str | None = None
    source_type: SourceType = SourceType.DISCOVERY_HTML
    product_category: ProductCategory = ProductCategory.GENERAL
    authority_score: int = 30


class BankConfig(BaseModel):
    code: str
    name: str
    official_domains: list[str]
    sitemaps: list[str] = Field(default_factory=list)
    seed_sources: list[SeedSource] = Field(default_factory=list)


class RegistryConfig(BaseModel):
    version: int = 1
    banks: list[BankConfig]
    discovery_keywords: list[str] = Field(default_factory=list)
    sitemap_include_patterns: list[str] = Field(default_factory=list)
    sitemap_exclude_patterns: list[str] = Field(default_factory=list)


class FetchResult(BaseModel):
    url: str
    final_url: str
    status_code: int | None = None
    content_type: str = ""
    raw_bytes: bytes = b""
    fetch_method: str = "httpx"  # httpx | playwright | local
    crawl_status: CrawlStatus = CrawlStatus.FETCHED
    error: str | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    model_config = {"arbitrary_types_allowed": True}


class ParsedPage(BaseModel):
    page_number: int = Field(ge=1)
    markdown: str
    section_heading: str | None = None
    has_tables: bool = False
    char_count: int = 0


class ParsedDocument(BaseModel):
    doc_id: str
    bank_code: str
    source_url: str
    source_type: SourceType
    product_category: ProductCategory = ProductCategory.GENERAL
    product_hint: str | None = None
    title: str | None = None
    content_sha256: str
    mime_type: str
    authority_score: int
    effective_date: str | None = None
    pages: list[ParsedPage]
    parser_used: str
    discovered_links: list[str] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    extra: dict[str, Any] = Field(default_factory=dict)


class NormalizedChunk(BaseModel):
    vector_id: str
    doc_id: str
    content_sha256: str
    bank_code: str
    source_url: str
    source_type: SourceType
    product_category: ProductCategory
    product_hint: str | None = None
    title: str | None = None
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    section_heading: str | None = None
    authority_score: int
    effective_date: str | None = None
    has_table: bool = False
    gst_exclusive_hint: bool | None = None
    mentions_inr_amount: bool = False
    mentions_percentage: bool = False
    location_tiers: list[str] = Field(default_factory=list)
    card_networks: list[str] = Field(default_factory=list)
    text: str
    char_count: int
    fetched_at: str

    def to_pinecone_metadata(self, max_text_bytes: int = 30000) -> dict[str, Any]:
        """Convert to flat Pinecone-compatible metadata (no None values or nested dicts)."""
        text_bytes = self.text.encode("utf-8")
        if len(text_bytes) > max_text_bytes:
            text_value = text_bytes[:max_text_bytes].decode("utf-8", errors="ignore")
        else:
            text_value = self.text

        meta: dict[str, Any] = {
            "doc_id": self.doc_id,
            "content_sha256": self.content_sha256,
            "bank_code": self.bank_code,
            "source_url": self.source_url,
            "source_type": self.source_type.value,
            "product_category": self.product_category.value,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "authority_score": self.authority_score,
            "has_table": self.has_table,
            "mentions_inr_amount": self.mentions_inr_amount,
            "mentions_percentage": self.mentions_percentage,
            "char_count": self.char_count,
            "fetched_at": self.fetched_at,
            "text": text_value,
        }
        if self.product_hint:
            meta["product_hint"] = self.product_hint
        if self.title:
            meta["title"] = self.title
        if self.section_heading:
            meta["section_heading"] = self.section_heading
        if self.effective_date:
            meta["effective_date"] = self.effective_date
        if self.gst_exclusive_hint is not None:
            meta["gst_exclusive_hint"] = self.gst_exclusive_hint
        if self.location_tiers:
            meta["location_tiers"] = self.location_tiers
        if self.card_networks:
            meta["card_networks"] = self.card_networks
        return meta


class IngestionSummary(BaseModel):
    source: str
    bank_code: str
    doc_id: str | None = None
    crawl_status: CrawlStatus
    content_sha256: str | None = None
    pages_parsed: int = 0
    chunks_created: int = 0
    vectors_upserted: int = 0
    discovered_links_count: int = 0
    snapshot_path: str | None = None
    error: str | None = None
    dry_run: bool = False
