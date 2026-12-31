"""Content-addressed snapshot archive and SQLite crawl manifest."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_extraction.models import CrawlStatus, ParsedDocument


class SnapshotStore:
    """Archives raw HTML/PDF + parsed Markdown by SHA-256 and tracks document versions."""

    def __init__(self, snapshot_dir: Path, manifest_db_path: Path) -> None:
        self.snapshot_dir = snapshot_dir
        self.manifest_db_path = manifest_db_path
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.manifest_db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    bank_code TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    product_category TEXT NOT NULL,
                    latest_sha256 TEXT,
                    crawl_status TEXT NOT NULL,
                    pages_parsed INTEGER DEFAULT 0,
                    chunks_created INTEGER DEFAULT 0,
                    vectors_upserted INTEGER DEFAULT 0,
                    snapshot_path TEXT,
                    effective_date TEXT,
                    error TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    UNIQUE(doc_id, content_sha256)
                )
                """
            )

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def find_indexed_by_sha256(self, bank_code: str, content_sha256: str) -> dict[str, Any] | None:
        """Return an already-indexed document for the same bank with identical content bytes."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE bank_code = ? AND latest_sha256 = ? AND vectors_upserted > 0
                LIMIT 1
                """,
                (bank_code.upper(), content_sha256),
            ).fetchone()
            return dict(row) if row else None

    def is_unchanged(self, doc_id: str, content_sha256: str) -> bool:
        existing = self.get_document(doc_id)
        return bool(
            existing
            and existing.get("latest_sha256") == content_sha256
            and existing.get("vectors_upserted", 0) > 0
        )

    def save_snapshot(self, doc: ParsedDocument, raw_bytes: bytes) -> Path:
        """Persist raw bytes, page-tagged Markdown, and metadata JSON for audit & ML corpus reuse."""
        ext = "pdf" if doc.mime_type == "application/pdf" else "html"
        folder = self.snapshot_dir / doc.bank_code.lower() / doc.doc_id / doc.content_sha256[:16]
        folder.mkdir(parents=True, exist_ok=True)

        (folder / f"raw.{ext}").write_bytes(raw_bytes)

        md_parts = [f"<!-- [Page {p.page_number}] -->\n\n{p.markdown}" for p in doc.pages]
        (folder / "parsed.md").write_text("\n\n---\n\n".join(md_parts), encoding="utf-8")

        meta = doc.model_dump(mode="json")
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO snapshots (doc_id, content_sha256, snapshot_path, fetched_at)
                VALUES (?, ?, ?, ?)
                """,
                (doc.doc_id, doc.content_sha256, str(folder), doc.fetched_at.isoformat()),
            )
        return folder

    def record_status(
        self,
        *,
        doc_id: str,
        bank_code: str,
        source_url: str,
        source_type: str,
        product_category: str,
        crawl_status: CrawlStatus,
        content_sha256: str | None = None,
        pages_parsed: int = 0,
        chunks_created: int = 0,
        vectors_upserted: int = 0,
        snapshot_path: str | None = None,
        effective_date: str | None = None,
        error: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, bank_code, source_url, source_type, product_category,
                    latest_sha256, crawl_status, pages_parsed, chunks_created,
                    vectors_upserted, snapshot_path, effective_date, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    bank_code = excluded.bank_code,
                    source_url = excluded.source_url,
                    source_type = excluded.source_type,
                    product_category = excluded.product_category,
                    latest_sha256 = COALESCE(excluded.latest_sha256, documents.latest_sha256),
                    crawl_status = excluded.crawl_status,
                    pages_parsed = CASE WHEN excluded.pages_parsed > 0 THEN excluded.pages_parsed ELSE documents.pages_parsed END,
                    chunks_created = CASE WHEN excluded.chunks_created > 0 THEN excluded.chunks_created ELSE documents.chunks_created END,
                    vectors_upserted = CASE WHEN excluded.vectors_upserted > 0 THEN excluded.vectors_upserted ELSE documents.vectors_upserted END,
                    snapshot_path = COALESCE(excluded.snapshot_path, documents.snapshot_path),
                    effective_date = COALESCE(excluded.effective_date, documents.effective_date),
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    bank_code,
                    source_url,
                    source_type,
                    product_category,
                    content_sha256,
                    crawl_status.value,
                    pages_parsed,
                    chunks_created,
                    vectors_upserted,
                    snapshot_path,
                    effective_date,
                    error,
                    now,
                ),
            )

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            by_status = dict(
                conn.execute(
                    "SELECT crawl_status, COUNT(*) FROM documents GROUP BY crawl_status"
                ).fetchall()
            )
            by_bank = dict(
                conn.execute(
                    "SELECT bank_code, COUNT(*) FROM documents GROUP BY bank_code"
                ).fetchall()
            )
            total_vectors = (
                conn.execute("SELECT COALESCE(SUM(vectors_upserted), 0) FROM documents").fetchone()[
                    0
                ]
            )
            total_snapshots = conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        return {
            "total_documents": total,
            "total_snapshots": total_snapshots,
            "total_vectors_upserted": total_vectors,
            "by_status": by_status,
            "by_bank": by_bank,
        }

    def list_documents(self, *, bank_code: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if bank_code:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE bank_code = ? ORDER BY updated_at DESC LIMIT ?",
                    (bank_code.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]
