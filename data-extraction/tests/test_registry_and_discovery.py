from pathlib import Path

from data_extraction.discovery import extract_relevant_links, parse_sitemap_xml
from data_extraction.models import ProductCategory, SourceType
from data_extraction.registry import (
    authority_score_for,
    get_bank,
    infer_product_category,
    infer_source_type,
    is_official_url,
    load_registry,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "sources.yaml"


def test_registry_loads_top_5_banks() -> None:
    reg = load_registry(CONFIG_PATH)
    codes = {b.code for b in reg.banks}
    assert codes == {"HDFC", "ICICI", "SBI", "AXIS", "KOTAK"}


def test_official_domain_allowlist_and_sbi_split() -> None:
    reg = load_registry(CONFIG_PATH)
    sbi = get_bank(reg, "SBI")
    assert is_official_url("https://sbi.co.in/web/personal-banking", sbi) is True
    assert is_official_url("https://www.sbicard.com/en/personal/credit-cards.page", sbi) is True
    assert is_official_url("https://evil-sbicard.com/fake.pdf", sbi) is False
    assert is_official_url("https://hdfcbank.com/foo", sbi) is False


def test_source_type_and_authority_precedence() -> None:
    mitc = infer_source_type("https://www.hdfcbank.com/docs/regalia-mitc.pdf")
    soc = infer_source_type("https://www.hdfcbank.com/docs/schedule-of-charges.pdf")
    kfs = infer_source_type("https://www.hdfcbank.com/docs/kfs-loan.pdf")
    assert mitc == SourceType.MITC_PDF
    assert soc == SourceType.SOC_PDF
    assert kfs == SourceType.KFS_PDF
    assert authority_score_for(mitc) > authority_score_for(SourceType.PRODUCT_HTML)
    assert infer_product_category("https://www.sbicard.com/cashback.page") == ProductCategory.CREDIT_CARD


def test_extract_relevant_links_and_sitemap() -> None:
    reg = load_registry(CONFIG_PATH)
    hdfc = get_bank(reg, "HDFC")
    html = """
    <html><body>
      <a href="/content/mitc-regalia.pdf">Regalia MITC</a>
      <a href="/personal/fees-and-charges">Schedule of Charges</a>
      <a href="/assets/banner.png">Banner</a>
      <a href="https://thirdparty.example/mitc.pdf">External PDF</a>
    </body></html>
    """
    links = extract_relevant_links(
        html, "https://www.hdfcbank.com/cards", hdfc, reg.discovery_keywords
    )
    assert "https://www.hdfcbank.com/content/mitc-regalia.pdf" in links
    assert "https://www.hdfcbank.com/personal/fees-and-charges" in links
    assert not any("banner.png" in u for u in links)
    assert not any("thirdparty.example" in u for u in links)

    sitemap = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://www.hdfcbank.com/docs/soc.pdf</loc></url>
      <url><loc>https://www.hdfcbank.com/about-us</loc></url>
      <url><loc>https://spoof.com/docs/soc.pdf</loc></url>
    </urlset>"""
    found = parse_sitemap_xml(sitemap, hdfc, reg.discovery_keywords)
    assert found == ["https://www.hdfcbank.com/docs/soc.pdf"]
