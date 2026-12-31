"""Same-domain link, robots.txt, and sitemap/sitemapindex discovery for official Indian banks."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from data_extraction.models import (
    BankConfig,
    ProductCategory,
    SeedSource,
    SitemapEntry,
    SourceType,
)
from data_extraction.registry import (
    authority_score_for,
    canonicalize_url,
    infer_product_category,
    infer_source_type,
    is_official_url,
)

_SKIP_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".mp4",
    ".mp3",
    ".zip",
    ".ashx",
)

_ROBOTS_SITEMAP_RE = re.compile(r"(?im)^\s*sitemap\s*:\s*(\S+)\s*$")

# Short acronym tokens must match on token boundaries so e.g. "soc" never matches "society"/"social".
_BOUNDARY_KEYWORDS = {"soc", "kfs", "mitc"}


def _matches_keyword(value: str, keyword: str) -> bool:
    kw = keyword.lower().strip()
    if not kw:
        return False
    low = value.lower()
    if kw in _BOUNDARY_KEYWORDS or (len(kw) <= 3 and kw.isalpha()):
        return re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low) is not None
    return kw in low


def _matches_any(value: str, patterns: list[str]) -> bool:
    low = value.lower()
    return any(p.lower() in low for p in patterns if p)


def _matches_any_keyword(value: str, keywords: list[str]) -> bool:
    return any(_matches_keyword(value, k) for k in keywords)


def is_excluded_url(url: str, exclude_patterns: list[str] | None = None) -> bool:
    """Return True if a URL matches excluded file extensions or junk URL patterns."""
    parsed = urlparse(url)
    path_low = parsed.path.lower()
    if path_low.endswith(_SKIP_EXTENSIONS):
        return True
    if exclude_patterns and _matches_any(url, exclude_patterns):
        return True
    return False


def extract_relevant_links(
    html: str,
    base_url: str,
    bank: BankConfig,
    keywords: list[str],
    *,
    exclude_patterns: list[str] | None = None,
    max_links: int = 40,
) -> list[str]:
    """Extract same-domain PDF and MITC/SOC/KFS/terms links from an HTML document."""
    soup = BeautifulSoup(html, "lxml")
    kw_lower = [k.lower() for k in keywords]
    excludes = exclude_patterns or []
    seen: set[str] = set()
    results: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        full_url = canonicalize_url(urljoin(base_url, href))
        if full_url in seen or not is_official_url(full_url, bank):
            continue

        if is_excluded_url(full_url, excludes):
            continue

        anchor_text = anchor.get_text(" ", strip=True).lower()
        combined = f"{full_url.lower()} {anchor_text}"
        has_keyword = _matches_any_keyword(combined, kw_lower)

        # Only follow PDFs or HTML links that actually match banking/fee/terms keywords.
        if has_keyword:
            seen.add(full_url)
            results.append(full_url)
            if len(results) >= max_links:
                break

    return results


def extract_robots_sitemaps(robots_text: str, bank: BankConfig) -> list[str]:
    """Extract official-domain Sitemap: declarations from a bank's robots.txt."""
    seen: set[str] = set()
    sitemaps: list[str] = []
    for match in _ROBOTS_SITEMAP_RE.finditer(robots_text):
        candidate = canonicalize_url(match.group(1))
        if candidate not in seen and is_official_url(candidate, bank):
            seen.add(candidate)
            sitemaps.append(candidate)
    return sitemaps


def is_sitemap_index(xml_bytes: bytes) -> bool:
    """Return True if the XML root element is a <sitemapindex>."""
    try:
        root = ET.fromstring(xml_bytes.lstrip())
    except ET.ParseError:
        return False
    return root.tag.endswith("sitemapindex")


def parse_sitemap_index(
    xml_bytes: bytes,
    bank: BankConfig,
    *,
    exclude_patterns: list[str] | None = None,
    max_sitemaps: int = 20,
) -> list[str]:
    """Parse a <sitemapindex> XML document and return non-excluded official child sitemap URLs."""
    try:
        root = ET.fromstring(xml_bytes.lstrip())
    except ET.ParseError:
        return []
    if not root.tag.endswith("sitemapindex"):
        return []

    excludes = exclude_patterns or []
    seen: set[str] = set()
    children: list[str] = []

    for node in root:
        if not node.tag.endswith("sitemap"):
            continue
        loc_el = next((c for c in node if c.tag.endswith("loc") and c.text), None)
        if loc_el is None or not loc_el.text:
            continue
        candidate = canonicalize_url(loc_el.text)
        if candidate in seen or not is_official_url(candidate, bank):
            continue
        if excludes and _matches_any(candidate, excludes):
            continue
        seen.add(candidate)
        children.append(candidate)
        if len(children) >= max_sitemaps:
            break

    return children


def extract_sitemap_entries(
    xml_bytes: bytes,
    bank: BankConfig,
    keywords: list[str],
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    max_urls: int = 200,
) -> list[SitemapEntry]:
    """Parse a <urlset> XML sitemap into typed, filtered SitemapEntry objects with <lastmod>."""
    try:
        root = ET.fromstring(xml_bytes.lstrip())
    except ET.ParseError:
        return []

    includes = [*(keywords or []), *(include_patterns or [])]
    excludes = exclude_patterns or []
    seen: set[str] = set()
    entries: list[SitemapEntry] = []

    for node in root:
        if not node.tag.endswith("url"):
            continue
        loc_el = next((c for c in node if c.tag.endswith("loc") and c.text), None)
        if loc_el is None or not loc_el.text:
            continue
        candidate = canonicalize_url(loc_el.text)
        if candidate in seen or not is_official_url(candidate, bank):
            continue

        path_low = urlparse(candidate).path.lower()
        if is_excluded_url(candidate, excludes):
            continue

        is_pdf = path_low.endswith(".pdf") or ".pdf?" in candidate.lower()
        matches_include = _matches_any_keyword(candidate, includes)
        # Accept PDFs only if they match banking keywords/include patterns to skip random brochures,
        # or accept any matching HTML/PDF page.
        if not matches_include:
            continue

        lastmod_el = next((c for c in node if c.tag.endswith("lastmod") and c.text), None)
        lastmod = lastmod_el.text.strip() if lastmod_el is not None and lastmod_el.text else None

        source_type = infer_source_type(
            candidate,
            content_type="application/pdf" if is_pdf else "text/html",
            fallback=SourceType.PRODUCT_HTML,
        )
        category = infer_product_category(candidate, fallback=ProductCategory.GENERAL)
        seen.add(candidate)
        entries.append(
            SitemapEntry(
                url=candidate,
                lastmod=lastmod,
                source_type=source_type,
                product_category=category,
                authority_score=authority_score_for(source_type),
            )
        )
        if len(entries) >= max_urls:
            break

    return entries


def parse_sitemap_xml(
    xml_bytes: bytes,
    bank: BankConfig,
    keywords: list[str],
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    max_urls: int = 200,
) -> list[str]:
    """Parse sitemap XML and return matching official bank URLs."""
    return [
        entry.url
        for entry in extract_sitemap_entries(
            xml_bytes,
            bank,
            keywords,
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
            max_urls=max_urls,
        )
    ]


def urls_to_seed_sources(
    urls: list[str],
    *,
    default_category: ProductCategory = ProductCategory.GENERAL,
) -> list[SeedSource]:
    """Convert discovered URLs into typed SeedSource objects."""
    seeds: list[SeedSource] = []
    for url in urls:
        st = infer_source_type(url, fallback=SourceType.DISCOVERY_HTML)
        cat = infer_product_category(url, fallback=default_category)
        seeds.append(SeedSource(url=url, source_type=st, product_category=cat))
    return seeds


def sitemap_entries_to_seed_sources(entries: list[SitemapEntry]) -> list[SeedSource]:
    """Convert SitemapEntry items into typed SeedSource objects."""
    return [
        SeedSource(
            url=entry.url,
            source_type=entry.source_type,
            product_category=entry.product_category,
        )
        for entry in entries
    ]
