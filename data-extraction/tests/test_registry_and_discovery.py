from pathlib import Path

from data_extraction.config import Settings
from data_extraction.discovery import (
    extract_relevant_links,
    extract_robots_sitemaps,
    extract_sitemap_entries,
    is_sitemap_index,
    parse_sitemap_index,
    parse_sitemap_xml,
)
from data_extraction.embeddings import MockEmbeddingProvider
from data_extraction.models import CrawlStatus, FetchResult, ProductCategory, SourceType
from data_extraction.pipeline import ExtractionPipeline
from data_extraction.registry import (
    authority_score_for,
    get_bank,
    infer_product_category,
    infer_source_type,
    is_official_url,
    load_registry,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "sources.yaml"


def test_registry_loads_live_banks_and_top_5_curated() -> None:
    reg = load_registry(CONFIG_PATH)
    codes = [b.code for b in reg.banks]
    assert len(codes) == len(set(codes)) == 88
    top5 = {"HDFC", "ICICI", "SBI", "AXIS", "KOTAK"}
    assert top5.issubset(set(codes))
    all_domains = [d.lower() for b in reg.banks for d in b.official_domains]
    assert len(all_domains) == len(set(all_domains))
    assert "mizuho.bank.in" not in all_domains
    for code in top5:
        bank = get_bank(reg, code)
        assert len(bank.sitemaps) >= 1
        assert len(bank.seed_sources) >= 1


def test_official_domain_allowlist_and_sbi_split() -> None:
    reg = load_registry(CONFIG_PATH)
    hdfc = get_bank(reg, "HDFC")
    icici = get_bank(reg, "ICICI")
    sbi = get_bank(reg, "SBI")
    axis = get_bank(reg, "AXIS")
    kotak = get_bank(reg, "KOTAK")

    assert is_official_url("https://www.hdfc.bank.in/credit-cards", hdfc) is True
    assert is_official_url("https://www.icici.bank.in/personal-banking/cards/credit-card", icici) is True
    assert is_official_url("https://sbi.bank.in/web/personal-banking/accounts/saving-account", sbi) is True
    assert is_official_url("https://www.sbicard.com/en/personal/credit-cards.html", sbi) is True
    assert is_official_url("https://www.axis.bank.in/cards/credit-card", axis) is True
    assert is_official_url("https://www.kotak.bank.in/en/personal-banking/cards/credit-cards.html", kotak) is True
    # Legacy domains remain allowlisted for redirects and older PDF links
    assert is_official_url("https://sbi.co.in/web/personal-banking", sbi) is True
    assert is_official_url("https://evil-hdfc.bank.in/fake.pdf", hdfc) is False
    assert is_official_url("https://evil-sbicard.com/fake.pdf", sbi) is False
    assert is_official_url("https://hdfc.bank.in/foo", sbi) is False


def test_source_type_and_authority_precedence() -> None:
    mitc = infer_source_type("https://www.hdfc.bank.in/docs/regalia-mitc.pdf")
    soc = infer_source_type("https://www.hdfc.bank.in/docs/schedule-of-charges.pdf")
    kfs = infer_source_type("https://www.hdfc.bank.in/docs/kfs-loan.pdf")
    assert mitc == SourceType.MITC_PDF
    assert soc == SourceType.SOC_PDF
    assert kfs == SourceType.KFS_PDF
    assert authority_score_for(mitc) > authority_score_for(SourceType.PRODUCT_HTML)
    assert infer_product_category("https://www.sbicard.com/cashback.html") == ProductCategory.CREDIT_CARD


def test_extract_relevant_links_and_sitemap() -> None:
    reg = load_registry(CONFIG_PATH)
    hdfc = get_bank(reg, "HDFC")
    html = """
    <html><body>
      <a href="/content/mitc-regalia.pdf">Regalia MITC</a>
      <a href="/personal/fees-and-charges">Schedule of Charges</a>
      <a href="/malayalam/forex-cards/terms-and-conditions">Malayalam Terms</a>
      <a href="/pdfs/terms-condition-hindi.pdf">Hindi PDF</a>
      <a href="/pdfs/terms-condition-marathi.pdf">Marathi PDF</a>
      <a href="/assets/banner.png">Banner</a>
      <a href="https://thirdparty.example/mitc.pdf">External PDF</a>
    </body></html>
    """
    links = extract_relevant_links(
        html,
        "https://www.hdfc.bank.in/credit-cards",
        hdfc,
        reg.discovery_keywords,
        exclude_patterns=reg.sitemap_exclude_patterns,
    )
    assert "https://www.hdfc.bank.in/content/mitc-regalia.pdf" in links
    assert "https://www.hdfc.bank.in/personal/fees-and-charges" in links
    assert not any("malayalam" in u for u in links)
    assert not any("hindi" in u for u in links)
    assert not any("marathi" in u for u in links)
    assert not any("banner.png" in u for u in links)
    assert not any("thirdparty.example" in u for u in links)

    sitemap = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://www.hdfc.bank.in/docs/soc.pdf</loc></url>
      <url><loc>https://www.hdfc.bank.in/about-us</loc></url>
      <url><loc>https://spoof.com/docs/soc.pdf</loc></url>
    </urlset>"""
    found = parse_sitemap_xml(sitemap, hdfc, reg.discovery_keywords)
    assert found == ["https://www.hdfc.bank.in/docs/soc.pdf"]


def test_soc_word_boundary_and_junk_excludes() -> None:
    reg = load_registry(CONFIG_PATH)
    bob = get_bank(reg, "BOB")
    assert infer_source_type("https://bankofbaroda.bank.in/docs/savings-soc.pdf") == SourceType.SOC_PDF
    assert infer_source_type("https://bankofbaroda.bank.in/docs/society-report.pdf") != SourceType.SOC_PDF

    sitemap = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://bankofbaroda.bank.in/handlers/bob/qrcode.ashx?place=SHREEDHAR%20SOCIETY</loc></url>
      <url><loc>https://bankofbaroda.bank.in/locate-us/atms/gujarat/omnagar-society</loc></url>
      <url><loc>https://bankofbaroda.bank.in/document/BOBAnnualReport2025.pdf</loc></url>
      <url><loc>https://bankofbaroda.bank.in/social-media-fraud-awareness</loc></url>
      <url><loc>https://bankofbaroda.bank.in/docs/savings-soc-2026.pdf</loc></url>
    </urlset>"""
    entries = extract_sitemap_entries(
        sitemap,
        bob,
        reg.discovery_keywords,
        include_patterns=reg.sitemap_include_patterns,
        exclude_patterns=reg.sitemap_exclude_patterns,
    )
    assert [e.url for e in entries] == ["https://bankofbaroda.bank.in/docs/savings-soc-2026.pdf"]


def test_sitemap_index_and_lastmod_filtering() -> None:
    reg = load_registry(CONFIG_PATH)
    hdfc = get_bank(reg, "HDFC")

    robots = """
    User-agent: *
    Sitemap: https://www.hdfc.bank.in/pdf-sitemap.xml
    Sitemap: https://evil.example/sitemap.xml
    """
    assert extract_robots_sitemaps(robots, hdfc) == ["https://www.hdfc.bank.in/pdf-sitemap.xml"]

    index_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://www.hdfc.bank.in/main-sitemap.xml</loc></sitemap>
      <sitemap><loc>https://www.hdfc.bank.in/hindi-sitemap.xml</loc></sitemap>
      <sitemap><loc>https://www.hdfc.bank.in/image-sitemap.xml</loc></sitemap>
      <sitemap><loc>https://external.example/sitemap.xml</loc></sitemap>
    </sitemapindex>"""
    assert is_sitemap_index(index_xml) is True
    assert parse_sitemap_index(
        index_xml, hdfc, exclude_patterns=reg.sitemap_exclude_patterns
    ) == ["https://www.hdfc.bank.in/main-sitemap.xml"]

    urlset_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url>
        <loc>https://www.hdfc.bank.in/credit-cards/regalia-gold-credit-card</loc>
        <lastmod>2026-12-01</lastmod>
      </url>
      <url>
        <loc>https://www.hdfc.bank.in/blogs/credit-card-tips</loc>
        <lastmod>2026-12-05</lastmod>
      </url>
      <url>
        <loc>https://www.hdfc.bank.in/content/regalia-mitc.pdf</loc>
        <lastmod>2026-12-10</lastmod>
      </url>
    </urlset>"""
    entries = extract_sitemap_entries(
        urlset_xml,
        hdfc,
        reg.discovery_keywords,
        include_patterns=reg.sitemap_include_patterns,
        exclude_patterns=reg.sitemap_exclude_patterns,
    )
    assert [e.url for e in entries] == [
        "https://www.hdfc.bank.in/credit-cards/regalia-gold-credit-card",
        "https://www.hdfc.bank.in/content/regalia-mitc.pdf",
    ]
    assert entries[1].lastmod == "2026-12-10"
    assert entries[1].source_type == SourceType.MITC_PDF


async def test_pipeline_discover_from_sitemaps_expands_index_and_ranks_pdfs_first(
    tmp_path: Path,
) -> None:
    class FakeSitemapFetcher:
        def __init__(self) -> None:
            self.payloads = {
                "https://www.axis.bank.in/sitemap.xml": b"""<?xml version="1.0" encoding="UTF-8"?>
                <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
                  <sitemap><loc>https://www.axis.bank.in/sitemap-english.xml</loc></sitemap>
                  <sitemap><loc>https://www.axis.bank.in/sitemap-blogs.xml</loc></sitemap>
                </sitemapindex>""",
                "https://www.axis.bank.in/sitemap-english.xml": b"""<?xml version="1.0" encoding="UTF-8"?>
                <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
                  <url><loc>https://www.axis.bank.in/cards/credit-card/atlas</loc><lastmod>2026-11-01</lastmod></url>
                  <url><loc>https://www.axis.bank.in/docs/atlas-mitc.pdf</loc><lastmod>2026-12-15</lastmod></url>
                  <url><loc>https://www.axis.bank.in/nri-banking/savings-account</loc></url>
                </urlset>""",
            }

        async def fetch(self, url: str) -> FetchResult:
            data = self.payloads.get(url)
            if data is None:
                return FetchResult(url=url, final_url=url, status_code=404, crawl_status=CrawlStatus.FAILED)
            return FetchResult(
                url=url,
                final_url=url,
                status_code=200,
                content_type="application/xml",
                raw_bytes=data,
                crawl_status=CrawlStatus.FETCHED,
            )

    settings = Settings(
        DATA_DIR=tmp_path,
        SNAPSHOT_DIR=tmp_path / "snapshots",
        MANIFEST_DB_PATH=tmp_path / "manifest.sqlite3",
        SOURCES_CONFIG_PATH=CONFIG_PATH,
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIMENSION=32,
    )
    pipeline = ExtractionPipeline(
        settings,
        fetcher=FakeSitemapFetcher(),
        embedding_provider=MockEmbeddingProvider(dimension=32),
    )
    axis = get_bank(pipeline.registry, "AXIS")
    entries = await pipeline.discover_from_sitemaps(axis, max_urls=10)
    assert [e.url for e in entries] == [
        "https://www.axis.bank.in/docs/atlas-mitc.pdf",
        "https://www.axis.bank.in/cards/credit-card/atlas",
    ]
    assert entries[0].authority_score == 100
