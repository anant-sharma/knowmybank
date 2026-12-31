from pathlib import Path

from data_extraction.models import ProductCategory, SourceType
from data_extraction.parser import parse_html_document, parse_pdf_document
from data_extraction.registry import get_bank, load_registry

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "sources.yaml"


def test_parse_html_preserves_markdown_table() -> None:
    reg = load_registry(CONFIG_PATH)
    hdfc = get_bank(reg, "HDFC")
    html = b"""
    <!doctype html>
    <html>
      <head><title>HDFC Regalia Gold Charges</title></head>
      <body>
        <script>console.log('noise')</script>
        <main>
          <h1>Regalia Gold Credit Card Fees</h1>
          <p>Effective from 01/04/2026</p>
          <table>
            <thead><tr><th>Fee Type</th><th>Amount</th></tr></thead>
            <tbody>
              <tr><td>Annual Fee</td><td>Rs. 2,500 + GST</td></tr>
              <tr><td>Forex Markup</td><td>2% + GST</td></tr>
            </tbody>
          </table>
          <a href="/content/regalia-gold-mitc.pdf">Download MITC PDF</a>
        </main>
      </body>
    </html>
    """
    doc = parse_html_document(
        html,
        doc_id="hdfc-test1",
        bank=hdfc,
        source_url="https://www.hdfcbank.com/personal/pay/cards/credit-cards/regalia-gold",
        source_type=SourceType.PRODUCT_HTML,
        product_category=ProductCategory.CREDIT_CARD,
        discovery_keywords=reg.discovery_keywords,
    )
    assert len(doc.pages) == 1
    assert doc.pages[0].has_tables is True
    assert "| Annual Fee | Rs. 2,500 + GST |" in doc.pages[0].markdown
    assert doc.effective_date == "01/04/2026"
    assert "console.log" not in doc.pages[0].markdown
    assert "https://www.hdfcbank.com/content/regalia-gold-mitc.pdf" in doc.discovered_links


def test_parse_pdf_multipage_preserves_page_numbers() -> None:
    import pymupdf

    reg = load_registry(CONFIG_PATH)
    sbi = get_bank(reg, "SBI")

    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Cashback SBI Card MITC - Effective from 15 May 2026")
    p1.insert_text((72, 100), "Annual Fee: Rs. 999 + GST (waived on Rs. 2,00,000 spend)")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Foreign Currency Markup: 3.5% + GST")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    doc = parse_pdf_document(
        pdf_bytes,
        doc_id="sbi-test1",
        bank=sbi,
        source_url="https://www.sbicard.com/en/mitc.pdf",
        source_type=SourceType.MITC_PDF,
        product_category=ProductCategory.CREDIT_CARD,
    )
    assert len(doc.pages) == 2
    assert "999" in doc.pages[0].markdown
    assert "3.5%" in doc.pages[1].markdown
    assert doc.effective_date == "15 May 2026"
    assert doc.authority_score == 100
