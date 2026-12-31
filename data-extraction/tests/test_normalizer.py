from data_extraction.models import ParsedDocument, ParsedPage, ProductCategory, SourceType
from data_extraction.normalizer import chunk_document


def test_chunk_document_tags_indian_banking_metadata_and_redacts_pii() -> None:
    md = """# Savings Account Charges

Monthly Average Balance (MAB) requirements vary by tier:
- Metro: ₹10,000
- Urban: ₹5,000
- Semi-Urban: ₹2,500
- Rural: ₹1,000

Non-maintenance charges are 6% of shortfall + GST. Debit card networks: Visa and RuPay.
Example accidental PAN ABCDE1234F should never enter vector metadata.
"""
    doc = ParsedDocument(
        doc_id="axis-1234",
        bank_code="AXIS",
        source_url="https://www.axisbank.com/soc.pdf",
        source_type=SourceType.SOC_PDF,
        product_category=ProductCategory.SAVINGS_ACCOUNT,
        title="Axis SOC",
        content_sha256="abcdef1234567890abcdef",
        mime_type="application/pdf",
        authority_score=95,
        effective_date="01/04/2026",
        pages=[ParsedPage(page_number=3, markdown=md, has_tables=False, char_count=len(md))],
        parser_used="pymupdf",
    )
    chunks = chunk_document(doc, max_chars=1200, overlap_chars=100, min_chars=50)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.gst_exclusive_hint is True
    assert c.mentions_inr_amount is True
    assert c.mentions_percentage is True
    assert set(c.location_tiers) == {"metro", "urban", "semi_urban", "rural"}
    assert set(c.card_networks) == {"visa", "rupay"}
    assert "ABCDE1234F" not in c.text

    meta = c.to_pinecone_metadata()
    assert all(v is not None for v in meta.values())
    assert meta["bank_code"] == "AXIS"
    assert meta["page_number"] == 3
    assert meta["authority_score"] == 95


def test_chunk_document_repeats_markdown_table_header_on_split() -> None:
    header = "| Charge | Value |\n| --- | --- |"
    rows = "\n".join(f"| Fee item number {i} | Rs. {100 + i} + GST |" for i in range(40))
    md = f"{header}\n{rows}"
    doc = ParsedDocument(
        doc_id="hdfc-tbl",
        bank_code="HDFC",
        source_url="https://www.hdfcbank.com/soc.pdf",
        source_type=SourceType.SOC_PDF,
        product_category=ProductCategory.CREDIT_CARD,
        content_sha256="1111222233334444",
        mime_type="application/pdf",
        authority_score=95,
        pages=[ParsedPage(page_number=1, markdown=md, has_tables=True, char_count=len(md))],
        parser_used="pymupdf",
    )
    chunks = chunk_document(doc, max_chars=450, overlap_chars=50, min_chars=50)
    assert len(chunks) >= 2
    assert all(c.has_table for c in chunks)
    assert all("| Charge | Value |" in c.text for c in chunks)
