from pathlib import Path

import pytest

from data_extraction.config import Settings
from data_extraction.fetcher import PoliteFetcher, is_bot_challenge, looks_like_empty_js_shell
from data_extraction.models import CrawlStatus, FetchResult, ProductCategory, SourceType
from data_extraction.parser import PdfLimitExceeded, parse_html_document, parse_pdf_document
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
        source_url="https://www.hdfc.bank.in/credit-cards/regalia-gold-credit-card",
        source_type=SourceType.PRODUCT_HTML,
        product_category=ProductCategory.CREDIT_CARD,
        discovery_keywords=reg.discovery_keywords,
    )
    assert len(doc.pages) == 1
    assert doc.pages[0].has_tables is True
    assert "| Annual Fee | Rs. 2,500 + GST |" in doc.pages[0].markdown
    assert doc.effective_date == "01/04/2026"
    assert "console.log" not in doc.pages[0].markdown
    assert "https://www.hdfc.bank.in/content/regalia-gold-mitc.pdf" in doc.discovered_links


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


def test_parse_html_strips_header_chrome_and_tags_playwright() -> None:
    reg = load_registry(CONFIG_PATH)
    sbi = get_bank(reg, "SBI")
    html = b"""
    <!doctype html>
    <html>
      <head><title>SBI Card Elite</title></head>
      <body>
        <header>
          <div>Accessibility Options Reset Font Size Login To Account Quick Links</div>
        </header>
        <div class="product-detail">
          <h1>SBI Card ELITE</h1>
          <p>Annual Fee: Rs. 4,999 + GST. Complimentary movie tickets worth Rs. 6,000 every year.</p>
        </div>
        <footer>Copyright SBI Card</footer>
      </body>
    </html>
    """
    doc = parse_html_document(
        html,
        doc_id="sbi-elite-test",
        bank=sbi,
        source_url="https://www.sbicard.com/en/personal/credit-cards/sbi-card-elite.html",
        source_type=SourceType.PRODUCT_HTML,
        product_category=ProductCategory.CREDIT_CARD,
        discovery_keywords=reg.discovery_keywords,
        fetch_method="playwright",
    )
    md = doc.pages[0].markdown
    assert "Accessibility Options" not in md
    assert "Copyright SBI Card" not in md
    assert "4,999" in md
    assert doc.parser_used.endswith("+playwright")


def test_looks_like_empty_js_shell_ignores_mega_header() -> None:
    mega_header = "Navigation menu item " * 80
    html = f"""
    <!doctype html>
    <html>
      <body>
        <header>{mega_header}</header>
        <div class="product-detail" data-component="productDetail" data-path="/templatedata/card.json"></div>
        <script src="/static/app.js"></script>
        <footer>Footer links</footer>
      </body>
    </html>
    """.encode("utf-8")
    assert looks_like_empty_js_shell("text/html; charset=utf-8", html) is True


def test_visible_body_and_parser_preserve_main_inside_unclosed_header() -> None:
    reg = load_registry(CONFIG_PATH)
    axis = get_bank(reg, "AXIS")
    body_text = "Savings Account minimum average balance is Rs. 10,000. " * 12
    html = f"""
    <!doctype html>
    <html>
      <body>
        <header>
          <div>Top menu</div>
          <main>
            <h1>Prestige Savings Account</h1>
            <p>{body_text}</p>
          </main>
        </header>
        <script src="/app.js"></script>
      </body>
    </html>
    """.encode("utf-8")
    assert looks_like_empty_js_shell("text/html; charset=utf-8", html) is False
    doc = parse_html_document(
        html,
        doc_id="axis-unclosed-hdr",
        bank=axis,
        source_url="https://www.axis.bank.in/accounts/savings-account",
        source_type=SourceType.PRODUCT_HTML,
        product_category=ProductCategory.SAVINGS_ACCOUNT,
        discovery_keywords=reg.discovery_keywords,
    )
    assert "Prestige Savings Account" in doc.pages[0].markdown
    assert "Top menu" not in doc.pages[0].markdown


def test_parse_pdf_rejects_excessive_page_count() -> None:
    import pymupdf

    reg = load_registry(CONFIG_PATH)
    bank = get_bank(reg, "PSB")

    pdf = pymupdf.open()
    for i in range(5):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Annual Report Page {i + 1}")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    with pytest.raises(PdfLimitExceeded, match="5 pages"):
        parse_pdf_document(
            pdf_bytes,
            doc_id="psb-big",
            bank=bank,
            source_url="https://punjabandsind.bank.in/document/AnnualReport.pdf",
            source_type=SourceType.MITC_PDF,
            product_category=ProductCategory.GENERAL,
            max_pages=3,
        )


def test_is_bot_challenge_detects_perfdrive_radware() -> None:
    assert (
        is_bot_challenge(
            200,
            "<html><body>Redirecting...</body></html>",
            "https://validate.perfdrive.com/?ssa=abc&ssk=botmanager_support@radware.com",
        )
        is True
    )
    assert is_bot_challenge(200, "<html><body>Contact botmanager_support@radware.com</body></html>") is True
    assert is_bot_challenge(200, "<html><body>Savings Account fees Rs. 500</body></html>", "https://www.hdfc.bank.in/savings") is False


async def test_fetcher_keeps_httpx_when_playwright_returns_less_text(monkeypatch) -> None:
    import httpx
    import respx

    url = "https://www.icici.bank.in/personal-banking/cards/credit-card/rupay-credit-card"
    static_html = (
        b"<html><body><main><h1>RuPay Credit Card</h1>"
        + b"<p>Joining fee Rs 500 plus GST for Coral Credit Card.</p>" * 4
        + b"</main><div id='__next'></div><script src='/app.js'></script></body></html>"
    )
    promo_stub = b"<html><body><main><p>Open a Savings Account</p></main></body></html>"

    fetcher = PoliteFetcher(Settings(RESPECT_ROBOTS_TXT=False, RATE_LIMIT_RPS=100.0))

    async def fake_pw(target_url: str) -> FetchResult:
        return FetchResult(
            url=target_url,
            final_url=target_url,
            status_code=200,
            content_type="text/html; charset=utf-8",
            raw_bytes=promo_stub,
            fetch_method="playwright",
            crawl_status=CrawlStatus.FETCHED,
        )

    monkeypatch.setattr(fetcher, "_fetch_with_playwright", fake_pw)

    with respx.mock(assert_all_called=True) as router:
        router.get(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                content=static_html,
            )
        )
        res = await fetcher.fetch(url)

    assert res.crawl_status == CrawlStatus.FETCHED
    assert res.fetch_method == "httpx"
    assert b"Joining fee Rs 500" in res.raw_bytes


async def test_fetcher_uses_separate_max_sitemap_bytes_limit() -> None:
    import httpx
    import respx

    url = "https://bankofbaroda.bank.in/sitemap.xml"
    xml_body = b'<?xml version="1.0"?><urlset>' + b"<url><loc>https://bankofbaroda.bank.in/a</loc></url>" * 40 + b"</urlset>"
    assert len(xml_body) > 500

    fetcher = PoliteFetcher(
        Settings(
            RESPECT_ROBOTS_TXT=False,
            RATE_LIMIT_RPS=100.0,
            MAX_HTML_BYTES=500,
            MAX_SITEMAP_BYTES=50000,
        )
    )
    with respx.mock(assert_all_called=True) as router:
        router.get(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/xml"},
                content=xml_body,
            )
        )
        res = await fetcher.fetch(url)

    assert res.crawl_status == CrawlStatus.FETCHED
    assert len(res.raw_bytes) == len(xml_body)
