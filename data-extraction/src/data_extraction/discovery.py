"""Same-domain link and sitemap discovery for official bank MITC/SOC/KFS documents."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from data_extraction.models import BankConfig, ProductCategory, SeedSource, SourceType
from data_extraction.registry import (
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
)


def extract_relevant_links(
    html: str,
    base_url: str,
    bank: BankConfig,
    keywords: list[str],
    *,
    max_links: int = 40,
) -> list[str]:
    """Extract same-domain PDF and MITC/SOC/KFS/terms links from an HTML document."""
    soup = BeautifulSoup(html, "lxml")
    kw_lower = [k.lower() for k in keywords]
    seen: set[str] = set()
    results: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        full_url = canonicalize_url(urljoin(base_url, href))
        if full_url in seen or not is_official_url(full_url, bank):
            continue

        parsed = urlparse(full_url)
        path_low = parsed.path.lower()
        if path_low.endswith(_SKIP_EXTENSIONS):
            continue

        anchor_text = anchor.get_text(" ", strip=True).lower()
        combined = f"{full_url.lower()} {anchor_text}"
        is_pdf = path_low.endswith(".pdf") or ".pdf?" in full_url.lower()
        has_keyword = any(k in combined for k in kw_lower)

        if is_pdf or has_keyword:
            seen.add(full_url)
            results.append(full_url)
            if len(results) >= max_links:
                break

    return results


def parse_sitemap_xml(
    xml_bytes: bytes,
    bank: BankConfig,
    keywords: list[str],
    *,
    max_urls: int = 200,
) -> list[str]:
    """Parse sitemap XML and return matching official bank URLs."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    kw_lower = [k.lower() for k in keywords]
    seen: set[str] = set()
    urls: list[str] = []

    for elem in root.iter():
        if not elem.tag.endswith("loc") or not elem.text:
            continue
        candidate = canonicalize_url(elem.text)
        if candidate in seen or not is_official_url(candidate, bank):
            continue
        low = candidate.lower()
        if low.endswith(".pdf") or any(k in low for k in kw_lower):
            seen.add(candidate)
            urls.append(candidate)
            if len(urls) >= max_urls:
                break

    return urls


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
