"""Configuration settings loaded from environment variables or .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the standalone data-extraction pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Pinecone
    pinecone_api_key: str | None = Field(default=None, alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(default="knowmybank-docs", alias="PINECONE_INDEX_NAME")
    pinecone_namespace: str = Field(default="indian-banks-v1", alias="PINECONE_NAMESPACE")
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")
    pinecone_auto_create_index: bool = Field(default=True, alias="PINECONE_AUTO_CREATE_INDEX")
    pinecone_batch_size: int = Field(default=100, ge=1, le=500, alias="PINECONE_BATCH_SIZE")

    # Embeddings
    embedding_provider: Literal["fastembed", "pinecone", "mock"] = Field(
        default="fastembed", alias="EMBEDDING_PROVIDER"
    )
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=384, ge=8, le=4096, alias="EMBEDDING_DIMENSION")
    embedding_batch_size: int = Field(default=64, ge=1, le=512, alias="EMBEDDING_BATCH_SIZE")
    fastembed_cache_path: Path = Field(default=Path("/data/models"), alias="FASTEMBED_CACHE_PATH")

    # Storage & config
    data_dir: Path = Field(default=Path("/data"), alias="DATA_DIR")
    snapshot_dir: Path = Field(default=Path("/data/snapshots"), alias="SNAPSHOT_DIR")
    manifest_db_path: Path = Field(default=Path("/data/manifest.sqlite3"), alias="MANIFEST_DB_PATH")
    sources_config_path: Path = Field(
        default=Path("/app/config/sources.yaml"), alias="SOURCES_CONFIG_PATH"
    )

    # Fetching
    user_agent: str = Field(
        default=(
            "KnowMyBankExtractor/0.1 "
            "(+https://github.com/knowmybank; respectful public-document indexer)"
        ),
        alias="USER_AGENT",
    )
    request_timeout_seconds: float = Field(default=30.0, gt=0, alias="REQUEST_TIMEOUT_SECONDS")
    rate_limit_rps: float = Field(default=0.5, gt=0, alias="RATE_LIMIT_RPS")
    max_retries: int = Field(default=3, ge=1, le=8, alias="MAX_RETRIES")
    max_redirects: int = Field(default=6, ge=0, le=20, alias="MAX_REDIRECTS")
    respect_robots_txt: bool = Field(default=True, alias="RESPECT_ROBOTS_TXT")
    enable_playwright: bool = Field(default=True, alias="ENABLE_PLAYWRIGHT")
    playwright_timeout_ms: int = Field(default=30000, gt=0, alias="PLAYWRIGHT_TIMEOUT_MS")
    playwright_wait_ms: int = Field(default=4000, ge=0, le=20000, alias="PLAYWRIGHT_WAIT_MS")
    playwright_executable_path: str | None = Field(
        default=None, alias="PLAYWRIGHT_EXECUTABLE_PATH"
    )
    js_body_min_chars: int = Field(default=350, ge=50, le=5000, alias="JS_BODY_MIN_CHARS")

    # Guardrails against oversized/runaway PDFs and HTML
    max_pdf_bytes: int = Field(default=15 * 1024 * 1024, gt=0, alias="MAX_PDF_BYTES")
    max_html_bytes: int = Field(default=5 * 1024 * 1024, gt=0, alias="MAX_HTML_BYTES")
    max_sitemap_bytes: int = Field(default=20 * 1024 * 1024, gt=0, alias="MAX_SITEMAP_BYTES")
    max_pdf_pages: int = Field(default=100, ge=1, le=500, alias="MAX_PDF_PAGES")
    max_pdf_parse_seconds: float = Field(default=90.0, gt=0, alias="MAX_PDF_PARSE_SECONDS")

    # Chunking
    chunk_max_chars: int = Field(default=1800, ge=200, le=8000, alias="CHUNK_MAX_CHARS")
    chunk_overlap_chars: int = Field(default=250, ge=0, le=1000, alias="CHUNK_OVERLAP_CHARS")
    chunk_min_chars: int = Field(default=80, ge=1, le=1000, alias="CHUNK_MIN_CHARS")

    @field_validator("chunk_overlap_chars")
    @classmethod
    def _validate_overlap(cls, v: int, info) -> int:
        max_chars = info.data.get("chunk_max_chars", 1800)
        if v >= max_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_MAX_CHARS")
        return v

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fastembed_cache_path.mkdir(parents=True, exist_ok=True)
