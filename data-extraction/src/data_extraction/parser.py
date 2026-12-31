"""Table-preserving HTML and page-tagged PDF parsers for Indian bank documents."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from datetime import UTC, datetime

from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_md

from data_extraction.discovery import extract_relevant_links
from data_extraction.models import (
    BankConfig,
    ParsedDocument,
    ParsedPage,
    ProductCategory,
    SourceType,
)
from data_extraction.registry import authority_score_for

logger = logging.getLogger(__name__)

_EFFECTIVE_DATE_RE = re.compile(
    r"(?i)(?:w\.?e\.?f\.?|effective\s+(?:from|date)|updated\s+on|last\s+updated)"
    r"[\s:,-]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
)

_BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "iframe", "canvas")
_CHROME_TAGS = ("nav", "footer", "aside")


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_effective_date(text: str) -> str | None:
    """Extract an effective/updated date string if clearly present."""
    match = _EFFECTIVE_DATE_RE.search(text[:8000])
    if match:
        return match.group(1).strip()
    return None


def _table_rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert a 2D list of table cells into clean GitHub-Flavored Markdown."""
    cleaned_rows: list[list[str]] = []
    max_cols = 0
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "").strip()).replace("|", "\\|") for c in row]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))
    if not cleaned_rows or max_cols == 0:
        return ""
    # Pad short rows
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _clean_markdown(md: str) -> str:
    md = md.replace("\r\n", "\n").replace("\r", "\n")
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def _extract_first_heading(md: str) -> str | None:
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()[:200] or None
    return None


def parse_html_document(
    raw_bytes: bytes,
    *,
    doc_id: str,
    bank: BankConfig,
    source_url: str,
    source_type: SourceType,
    product_category: ProductCategory,
    discovery_keywords: list[str],
    exclude_patterns: list[str] | None = None,
    product_hint: str | None = None,
    mime_type: str = "text/html",
    fetched_at: datetime | None = None,
) -> ParsedDocument:
    """Parse HTML while preserving Markdown tables and extracting discovery links."""
    html_text = raw_bytes.decode("utf-8", errors="ignore")
    discovered = extract_relevant_links(
        html_text,
        source_url,
        bank,
        discovery_keywords,
        exclude_patterns=exclude_patterns,
    )

    soup = BeautifulSoup(html_text, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else None

    for tag in soup.find_all(_BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup.find_all(_CHROME_TAGS):
        # Preserve chrome only if it unexpectedly contains data tables
        if not tag.find("table"):
            tag.decompose()

    main_node = soup.find("main") or soup.find("article") or soup.body or soup
    has_tables = main_node.find("table") is not None
    md = _clean_markdown(html_to_md(str(main_node), heading_style="ATX", strip=["img"]))
    parser_used = "beautifulsoup+markdownify"

    if len(md) < 120:
        try:
            import trafilatura

            extracted = trafilatura.extract(
                html_text,
                include_tables=True,
                include_formatting=True,
                output_format="markdown",
            )
            if extracted and len(extracted.strip()) > len(md):
                md = _clean_markdown(extracted)
                parser_used = "trafilatura"
        except Exception as exc:  # noqa: BLE001
            logger.debug("trafilatura fallback skipped: %s", exc)

    page = ParsedPage(
        page_number=1,
        markdown=md,
        section_heading=_extract_first_heading(md) or title,
        has_tables=has_tables or ("| --- |" in md),
        char_count=len(md),
    )

    return ParsedDocument(
        doc_id=doc_id,
        bank_code=bank.code,
        source_url=source_url,
        source_type=source_type,
        product_category=product_category,
        product_hint=product_hint,
        title=title,
        content_sha256=compute_sha256(raw_bytes),
        mime_type=mime_type,
        authority_score=authority_score_for(source_type),
        effective_date=detect_effective_date(md),
        pages=[page],
        parser_used=parser_used,
        discovered_links=discovered,
        fetched_at=fetched_at or datetime.now(UTC),
    )


def _extract_pdf_with_pymupdf(raw_bytes: bytes) -> tuple[list[ParsedPage], str | None]:
    """Extract PDF pages and tables using PyMuPDF."""
    import pymupdf

    pages: list[ParsedPage] = []
    title: str | None = None
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        if doc.metadata and doc.metadata.get("title"):
            title = str(doc.metadata["title"]).strip() or None
        for idx, page in enumerate(doc, start=1):
            parts: list[str] = []
            text = (page.get_text("text") or "").strip()
            has_tables = False
            table_mds: list[str] = []
            if hasattr(page, "find_tables"):
                try:
                    finder = page.find_tables()
                    for table in finder.tables:
                        rows = table.extract()
                        md_table = _table_rows_to_markdown(rows)
                        if md_table:
                            has_tables = True
                            table_mds.append(md_table)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("PyMuPDF table extraction failed on page %d: %s", idx, exc)

            if text:
                parts.append(text)
            if table_mds:
                parts.append("\n\n### Extracted Tables\n\n" + "\n\n".join(table_mds))
            combined = _clean_markdown("\n\n".join(parts))
            pages.append(
                ParsedPage(
                    page_number=idx,
                    markdown=combined,
                    section_heading=_extract_first_heading(combined),
                    has_tables=has_tables,
                    char_count=len(combined),
                )
            )
    return pages, title


def _extract_pdf_with_pdfplumber(raw_bytes: bytes) -> list[ParsedPage]:
    """Fallback PDF extractor using pdfplumber for bordered fee schedules."""
    import pdfplumber

    pages: list[ParsedPage] = []
    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            tables = page.extract_tables() or []
            table_mds = [m for t in tables if (m := _table_rows_to_markdown(t))]
            parts: list[str] = []
            if text:
                parts.append(text)
            if table_mds:
                parts.append("\n\n### Extracted Tables\n\n" + "\n\n".join(table_mds))
            combined = _clean_markdown("\n\n".join(parts))
            pages.append(
                ParsedPage(
                    page_number=idx,
                    markdown=combined,
                    section_heading=_extract_first_heading(combined),
                    has_tables=bool(table_mds),
                    char_count=len(combined),
                )
            )
    return pages


def parse_pdf_document(
    raw_bytes: bytes,
    *,
    doc_id: str,
    bank: BankConfig,
    source_url: str,
    source_type: SourceType,
    product_category: ProductCategory,
    product_hint: str | None = None,
    fetched_at: datetime | None = None,
) -> ParsedDocument:
    """Parse a PDF page-by-page preserving page numbers and Markdown tables."""
    pages: list[ParsedPage] = []
    title: str | None = None
    parser_used = "pymupdf"

    try:
        pages, title = _extract_pdf_with_pymupdf(raw_bytes)
    except Exception as exc:  # noqa: BLE001
        logger.warning("PyMuPDF failed (%s); falling back to pdfplumber", exc)
        pages = []

    total_chars = sum(p.char_count for p in pages)
    any_tables = any(p.has_tables for p in pages)

    # Fallback to pdfplumber if PyMuPDF failed or extracted almost nothing / missed tables
    if not pages or total_chars < 50 or not any_tables:
        try:
            plumber_pages = _extract_pdf_with_pdfplumber(raw_bytes)
            plumber_chars = sum(p.char_count for p in plumber_pages)
            plumber_tables = any(p.has_tables for p in plumber_pages)
            if not pages or plumber_chars > total_chars * 1.15 or (plumber_tables and not any_tables):
                pages = plumber_pages
                parser_used = "pdfplumber"
        except Exception as exc:  # noqa: BLE001
            logger.warning("pdfplumber fallback failed: %s", exc)

    if not pages:
        pages = [ParsedPage(page_number=1, markdown="", char_count=0)]

    first_text = "\n\n".join(p.markdown for p in pages[:2])
    return ParsedDocument(
        doc_id=doc_id,
        bank_code=bank.code,
        source_url=source_url,
        source_type=source_type,
        product_category=product_category,
        product_hint=product_hint,
        title=title,
        content_sha256=compute_sha256(raw_bytes),
        mime_type="application/pdf",
        authority_score=authority_score_for(source_type),
        effective_date=detect_effective_date(first_text),
        pages=pages,
        parser_used=parser_used,
        fetched_at=fetched_at or datetime.now(UTC),
    )
