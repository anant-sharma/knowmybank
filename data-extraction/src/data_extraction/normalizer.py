"""Text normalization, Indian banking metadata tagging, and table-aware chunking."""

from __future__ import annotations

import re
import unicodedata

from data_extraction.models import NormalizedChunk, ParsedDocument
from data_extraction.privacy import redact_sensitive_text

_INR_RE = re.compile(r"(?:₹|\bRs\.?\s*|\bINR\s*)\s*\d[\d,]*(?:\.\d+)?", re.IGNORECASE)
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_GST_EXCLUSIVE_RE = re.compile(
    r"(?:\+\s*(?:applicable\s+)?gst|plus\s+(?:applicable\s+)?gst|excluding\s+gst|gst\s+extra|exclusive\s+of\s+gst)",
    re.IGNORECASE,
)
_GST_INCLUSIVE_RE = re.compile(
    r"(?:inclusive\s+of\s+gst|including\s+gst|incl\.?\s+gst)",
    re.IGNORECASE,
)

_LOCATION_TIERS = {
    "metro": re.compile(r"\bmetro\b", re.IGNORECASE),
    "urban": re.compile(r"\burban\b", re.IGNORECASE),
    "semi_urban": re.compile(r"\bsemi[\s-]?urban\b", re.IGNORECASE),
    "rural": re.compile(r"\brural\b", re.IGNORECASE),
}

_CARD_NETWORKS = {
    "visa": re.compile(r"\bvisa\b", re.IGNORECASE),
    "mastercard": re.compile(r"\bmaster\s?card\b", re.IGNORECASE),
    "rupay": re.compile(r"\brupay\b", re.IGNORECASE),
    "amex": re.compile(r"\b(?:amex|american express)\b", re.IGNORECASE),
    "diners": re.compile(r"\bdiners(?:\s+club)?\b", re.IGNORECASE),
}

_HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*$")


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace while preserving INR symbols, %, and Markdown tables."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return redact_sensitive_text(normalized.strip())


def detect_gst_exclusive_hint(text: str) -> bool | None:
    if _GST_EXCLUSIVE_RE.search(text):
        return True
    if _GST_INCLUSIVE_RE.search(text):
        return False
    return None


def _detect_tags(text: str, mapping: dict[str, re.Pattern[str]]) -> list[str]:
    return [label for label, pat in mapping.items() if pat.search(text)]


def _split_blocks(markdown: str) -> list[str]:
    """Split Markdown into paragraph/table blocks without breaking table rows."""
    blocks: list[str] = []
    current: list[str] = []
    for line in markdown.splitlines():
        if not line.strip():
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _split_oversized_block(block: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a single block exceeding max_chars by lines first, then character windows."""
    if len(block) <= max_chars:
        return [block]
    lines = block.splitlines()
    if len(lines) > 1:
        pieces: list[str] = []
        buf: list[str] = []
        buf_len = 0
        # Repeat table header if this block looks like a Markdown table
        is_table = len(lines) >= 2 and lines[0].startswith("|") and "---" in lines[1]
        header = lines[:2] if is_table else []
        header_len = sum(len(h) + 1 for h in header)
        start_idx = 2 if is_table else 0
        if is_table:
            buf = list(header)
            buf_len = header_len

        for line in lines[start_idx:]:
            line_len = len(line) + 1
            if buf and buf_len + line_len > max_chars and (not is_table or len(buf) > 2):
                pieces.append("\n".join(buf).strip())
                buf = list(header) if is_table else []
                buf_len = header_len if is_table else 0
            buf.append(line)
            buf_len += line_len
        if buf and (not is_table or len(buf) > 2):
            pieces.append("\n".join(buf).strip())
        if all(len(p) <= max_chars for p in pieces):
            return pieces

    step = max(1, max_chars - overlap_chars)
    out: list[str] = []
    for start in range(0, len(block), step):
        segment = block[start : start + max_chars].strip()
        if segment:
            out.append(segment)
        if start + max_chars >= len(block):
            break
    return out


def chunk_document(
    doc: ParsedDocument,
    *,
    max_chars: int = 1800,
    overlap_chars: int = 250,
    min_chars: int = 80,
) -> list[NormalizedChunk]:
    """Normalize and chunk a ParsedDocument into Pinecone-ready NormalizedChunk objects."""
    chunks: list[NormalizedChunk] = []
    fetched_iso = doc.fetched_at.isoformat()

    for page in doc.pages:
        clean_md = normalize_text(page.markdown)
        if not clean_md:
            continue

        current_heading = page.section_heading or doc.title
        blocks = _split_blocks(clean_md)
        expanded: list[tuple[str, str | None]] = []
        for block in blocks:
            first_line = block.splitlines()[0].strip()
            heading_match = _HEADING_RE.match(first_line)
            if heading_match:
                current_heading = heading_match.group(1)[:200]
            for piece in _split_oversized_block(block, max_chars, overlap_chars):
                expanded.append((piece, current_heading))

        buffer: list[str] = []
        buffer_heading: str | None = current_heading
        buffer_len = 0
        chunk_idx = 0

        def _flush(buf_text: str, heading: str | None) -> None:
            nonlocal chunk_idx
            text = buf_text.strip()
            if len(text) < min_chars:
                return
            vector_id = f"{doc.doc_id}::{doc.content_sha256[:12]}::p{page.page_number}::c{chunk_idx}"
            chunks.append(
                NormalizedChunk(
                    vector_id=vector_id,
                    doc_id=doc.doc_id,
                    content_sha256=doc.content_sha256,
                    bank_code=doc.bank_code,
                    source_url=doc.source_url,
                    source_type=doc.source_type,
                    product_category=doc.product_category,
                    product_hint=doc.product_hint,
                    title=doc.title,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    section_heading=heading,
                    authority_score=doc.authority_score,
                    effective_date=doc.effective_date,
                    has_table=("| --- |" in text) or ("|" in text and text.count("|") >= 6),
                    gst_exclusive_hint=detect_gst_exclusive_hint(text),
                    mentions_inr_amount=bool(_INR_RE.search(text)),
                    mentions_percentage=bool(_PCT_RE.search(text)),
                    location_tiers=_detect_tags(text, _LOCATION_TIERS),
                    card_networks=_detect_tags(text, _CARD_NETWORKS),
                    text=text,
                    char_count=len(text),
                    fetched_at=fetched_iso,
                )
            )
            chunk_idx += 1

        for piece, heading in expanded:
            piece_len = len(piece) + 2
            if buffer and buffer_len + piece_len > max_chars:
                full = "\n\n".join(buffer)
                _flush(full, buffer_heading)
                if overlap_chars > 0 and len(full) > overlap_chars:
                    tail = full[-overlap_chars:].lstrip()
                    buffer = [tail] if tail else []
                    buffer_len = len(tail)
                else:
                    buffer = []
                    buffer_len = 0
                buffer_heading = heading
            elif not buffer:
                buffer_heading = heading

            buffer.append(piece)
            buffer_len += piece_len

        if buffer:
            full = "\n\n".join(buffer)
            # If final chunk is tiny and we already flushed a chunk on this page, keep if >= min_chars
            # (or if it's the only text on the page and non-empty).
            if len(full.strip()) >= min_chars or (chunk_idx == 0 and len(full.strip()) > 0):
                min_backup = min_chars
                if chunk_idx == 0 and len(full.strip()) < min_backup:
                    # Emit small single-page documents as long as non-empty
                    text = full.strip()
                    vector_id = f"{doc.doc_id}::{doc.content_sha256[:12]}::p{page.page_number}::c0"
                    chunks.append(
                        NormalizedChunk(
                            vector_id=vector_id,
                            doc_id=doc.doc_id,
                            content_sha256=doc.content_sha256,
                            bank_code=doc.bank_code,
                            source_url=doc.source_url,
                            source_type=doc.source_type,
                            product_category=doc.product_category,
                            product_hint=doc.product_hint,
                            title=doc.title,
                            page_number=page.page_number,
                            chunk_index=0,
                            section_heading=buffer_heading,
                            authority_score=doc.authority_score,
                            effective_date=doc.effective_date,
                            has_table=("| --- |" in text) or ("|" in text and text.count("|") >= 6),
                            gst_exclusive_hint=detect_gst_exclusive_hint(text),
                            mentions_inr_amount=bool(_INR_RE.search(text)),
                            mentions_percentage=bool(_PCT_RE.search(text)),
                            location_tiers=_detect_tags(text, _LOCATION_TIERS),
                            card_networks=_detect_tags(text, _CARD_NETWORKS),
                            text=text,
                            char_count=len(text),
                            fetched_at=fetched_iso,
                        )
                    )
                else:
                    _flush(full, buffer_heading)

    return chunks
