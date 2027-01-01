"""Polite async HTTP fetcher with robots.txt, rate limiting, WAF detection, and Playwright fallback.

Anti-bot policy: CAPTCHAs, WAF challenges, and bot-protection pages are NEVER bypassed.
They are marked as `blocked_manual_required` so the user can upload the official PDF/HTML manually.
"""

from __future__ import annotations

import asyncio
import logging
import time
from urllib.parse import urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup
from protego import Protego

from data_extraction.config import Settings
from data_extraction.models import CrawlStatus, FetchResult

logger = logging.getLogger(__name__)

_CHALLENGE_MARKERS = (
    "verify you are human",
    "checking your browser",
    "cf-browser-verification",
    "attention required! | cloudflare",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
    "akamai ghost",
    "access denied",
    "request unsuccessful. incapsula",
    "pardon our interruption",
    "enable javascript and cookies to continue",
    "botmanager_support@radware.com",
    "radware bot manager",
)

_CHALLENGE_HOSTS = ("validate.perfdrive.com",)


def is_bot_challenge(status_code: int | None, html_text: str, final_url: str = "") -> bool:
    """Detect WAF/CAPTCHA/anti-bot responses without attempting to bypass them."""
    if final_url:
        host = urlparse(final_url).netloc.lower().split(":")[0]
        if any(host == ch or host.endswith("." + ch) for ch in _CHALLENGE_HOSTS):
            return True
    if status_code in {403, 429, 503}:
        low = html_text.lower()
        if any(marker in low for marker in _CHALLENGE_MARKERS) or status_code == 429:
            return True
    low = html_text[:20000].lower()
    # Strong challenge signatures even on 200 responses
    strong_markers = (
        "verify you are human",
        "cf-browser-verification",
        "attention required! | cloudflare",
        "request unsuccessful. incapsula",
        "pardon our interruption",
        "validate.perfdrive.com",
        "botmanager_support@radware.com",
        "radware bot manager",
    )
    if any(m in low for m in strong_markers):
        return True
    if ("g-recaptcha" in low or "h-captcha" in low or "cf-turnstile" in low) and len(
        BeautifulSoup(html_text[:15000], "lxml").get_text(" ", strip=True)
    ) < 500:
        return True
    return False


def _visible_body_length(raw_bytes: bytes) -> int:
    """Return non-chrome visible text length for comparing httpx vs Playwright HTML."""
    soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="ignore"), "lxml")
    return len(_visible_body_text(soup))


def _visible_body_text(soup: BeautifulSoup) -> str:
    """Extract visible text excluding page chrome (header/nav/footer/aside) and boilerplate.

    Some bank CMS templates leave <header>/<nav> unclosed so <main>/<article> sits inside them.
    Always inspect <main>/<article> first and never drop chrome tags that wrap main content.
    """
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "canvas"]):
        tag.decompose()
    main_node = soup.find("main") or soup.find("article")
    if main_node is not None:
        return main_node.get_text(" ", strip=True)
    for tag in soup.find_all(["header", "nav", "footer", "aside"]):
        if not tag.find(["table", "main", "article"]):
            tag.decompose()
    return soup.get_text(" ", strip=True)


def looks_like_empty_js_shell(content_type: str, raw_bytes: bytes, *, min_body_chars: int = 350) -> bool:
    """Heuristic check for client-side SPA / JS-hydrated pages needing browser rendering.

    Strips <header>, <nav>, <footer>, and <aside> first so large mega-menus do not hide an
    empty product-detail container waiting for JS/JSON hydration (e.g. sbicard.com).
    """
    if "html" not in content_type.lower() and not raw_bytes[:512].lstrip().startswith(
        (b"<!doctype", b"<html", b"<!DOCTYPE", b"<HTML")
    ):
        return False
    text = raw_bytes.decode("utf-8", errors="ignore")
    if "<script" not in text.lower():
        return False
    soup = BeautifulSoup(text, "lxml")
    has_hydration_marker = bool(
        soup.select_one('[data-component][data-path], [data-path$=".json"], #__next, #root, [ng-app]')
    )
    visible = _visible_body_text(soup)
    if len(visible) < min_body_chars:
        return True
    if has_hydration_marker and len(visible) < max(min_body_chars * 2, 700):
        return True
    return False


class PoliteFetcher:
    """Async rate-limited fetcher respecting robots.txt with optional Playwright fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._domain_locks: dict[str, asyncio.Lock] = {}
        self._last_request: dict[str, float] = {}
        self._robots_cache: dict[str, Protego | None] = {}
        self._min_interval = 1.0 / settings.rate_limit_rps

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.settings.user_agent,
            "Accept": (
                "text/html,application/xhtml+xml,application/pdf,"
                "application/xml;q=0.9,*/*;q=0.8"
            ),
            "Accept-Language": "en-IN,en;q=0.9",
        }

    async def _rate_limit(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        lock = self._domain_locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last = self._last_request.get(host, 0.0)
            wait = self._min_interval - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request[host] = time.monotonic()

    async def _is_allowed_by_robots(self, client: httpx.AsyncClient, url: str) -> bool:
        if not self.settings.respect_robots_txt:
            return True
        parsed = urlparse(url)
        origin = urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            try:
                await self._rate_limit(robots_url)
                resp = await client.get(robots_url, headers=self._headers(), follow_redirects=True)
                if resp.status_code == 200 and resp.text.strip():
                    self._robots_cache[origin] = Protego.parse(resp.text)
                else:
                    self._robots_cache[origin] = None
            except httpx.HTTPError:
                self._robots_cache[origin] = None

        parser = self._robots_cache[origin]
        if parser is None:
            return True
        return parser.can_fetch(url, self.settings.user_agent)

    async def fetch(self, url: str) -> FetchResult:
        """Fetch a URL politely using httpx, falling back to Playwright for JS-hydrated shells."""
        async with httpx.AsyncClient(
            http2=True,
            timeout=self.settings.request_timeout_seconds,
            follow_redirects=True,
            max_redirects=self.settings.max_redirects,
        ) as client:
            if not await self._is_allowed_by_robots(client, url):
                logger.info("Blocked by robots.txt: %s", url)
                return FetchResult(
                    url=url,
                    final_url=url,
                    crawl_status=CrawlStatus.ROBOTS_DISALLOWED,
                    error="Disallowed by robots.txt",
                )

            last_err: str | None = None
            status_code: int | None = None
            content_type = ""
            final_url = url
            raw = b""
            got_response = False

            for attempt in range(1, self.settings.max_retries + 1):
                try:
                    await self._rate_limit(url)
                    async with client.stream("GET", url, headers=self._headers()) as response:
                        status_code = response.status_code
                        content_type = response.headers.get("content-type", "")
                        final_url = str(response.url)

                        if status_code in {500, 502, 504} and attempt < self.settings.max_retries:
                            await asyncio.sleep(2.0 * attempt)
                            continue

                        is_pdf_hint = (
                            "application/pdf" in content_type.lower()
                            or final_url.lower().split("?")[0].endswith(".pdf")
                        )
                        is_xml_sitemap_hint = (
                            "xml" in content_type.lower()
                            or final_url.lower().split("?")[0].endswith(".xml")
                        )
                        if is_pdf_hint:
                            size_limit = self.settings.max_pdf_bytes
                        elif is_xml_sitemap_hint:
                            size_limit = self.settings.max_sitemap_bytes
                        else:
                            size_limit = self.settings.max_html_bytes
                        cl_header = response.headers.get("content-length")
                        if cl_header and cl_header.isdigit() and int(cl_header) > size_limit:
                            mb = int(cl_header) / (1024 * 1024)
                            cap_mb = size_limit / (1024 * 1024)
                            logger.info(
                                "Skipping oversized response (%.1f MB > %.1f MB): %s",
                                mb,
                                cap_mb,
                                final_url,
                            )
                            return FetchResult(
                                url=url,
                                final_url=final_url,
                                status_code=status_code,
                                content_type=content_type,
                                crawl_status=CrawlStatus.SKIPPED,
                                error=f"Response exceeds size limit ({mb:.1f} MB > {cap_mb:.1f} MB)",
                            )

                        buf = bytearray()
                        async for chunk in response.aiter_bytes():
                            buf.extend(chunk)
                            if len(buf) > size_limit:
                                cap_mb = size_limit / (1024 * 1024)
                                logger.info(
                                    "Aborting oversized stream (> %.1f MB): %s",
                                    cap_mb,
                                    final_url,
                                )
                                return FetchResult(
                                    url=url,
                                    final_url=final_url,
                                    status_code=status_code,
                                    content_type=content_type,
                                    crawl_status=CrawlStatus.SKIPPED,
                                    error=f"Response stream exceeded size limit ({cap_mb:.1f} MB)",
                                )
                        raw = bytes(buf)
                        got_response = True
                        break
                except httpx.TooManyRedirects:
                    return FetchResult(
                        url=url,
                        final_url=final_url,
                        crawl_status=CrawlStatus.FAILED,
                        error=f"Exceeded max redirects ({self.settings.max_redirects}).",
                    )
                except httpx.HTTPError as exc:
                    last_err = str(exc)
                    if attempt < self.settings.max_retries:
                        await asyncio.sleep(2.0 * attempt)

            if not got_response or status_code is None:
                return FetchResult(
                    url=url,
                    final_url=url,
                    crawl_status=CrawlStatus.FAILED,
                    error=last_err or "Unknown HTTP error",
                )

            is_pdf = "application/pdf" in content_type.lower() or raw[:5] == b"%PDF-"

            if not is_pdf:
                preview = raw.decode("utf-8", errors="ignore")
                if is_bot_challenge(status_code, preview, final_url):
                    return FetchResult(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        content_type=content_type,
                        raw_bytes=raw,
                        fetch_method="httpx",
                        crawl_status=CrawlStatus.BLOCKED_MANUAL_REQUIRED,
                        error="Anti-bot / WAF / CAPTCHA gate detected; upload manually.",
                    )

            if status_code >= 400:
                if status_code in {403, 429}:
                    return FetchResult(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        content_type=content_type,
                        raw_bytes=raw,
                        fetch_method="httpx",
                        crawl_status=CrawlStatus.BLOCKED_MANUAL_REQUIRED,
                        error=f"HTTP {status_code}; manual upload recommended.",
                    )
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    content_type=content_type,
                    raw_bytes=raw,
                    fetch_method="httpx",
                    crawl_status=CrawlStatus.FAILED,
                    error=f"HTTP {status_code}",
                )

            if not is_pdf and self.settings.enable_playwright and looks_like_empty_js_shell(
                content_type, raw, min_body_chars=self.settings.js_body_min_chars
            ):
                logger.info("Detected JS-hydrated shell; trying Playwright fallback for %s", final_url)
                pw_result = await self._fetch_with_playwright(final_url)
                if pw_result.crawl_status == CrawlStatus.BLOCKED_MANUAL_REQUIRED:
                    return pw_result
                if pw_result.crawl_status == CrawlStatus.FETCHED:
                    httpx_len = _visible_body_length(raw)
                    pw_len = _visible_body_length(pw_result.raw_bytes)
                    if pw_len > httpx_len:
                        return pw_result
                    logger.info(
                        "Keeping httpx response for %s (Playwright body %d <= httpx body %d chars)",
                        final_url,
                        pw_len,
                        httpx_len,
                    )

            return FetchResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                content_type=content_type,
                raw_bytes=raw,
                fetch_method="httpx",
                crawl_status=CrawlStatus.FETCHED,
            )

    async def _fetch_with_playwright(self, url: str) -> FetchResult:
        """Render a JS-heavy public page in headless Chromium without anti-bot bypass."""
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            return FetchResult(
                url=url,
                final_url=url,
                fetch_method="playwright",
                crawl_status=CrawlStatus.FAILED,
                error="Playwright is not installed.",
            )

        try:
            async with async_playwright() as pw:
                launch_kwargs: dict[str, object] = {"headless": True}
                if self.settings.playwright_executable_path:
                    launch_kwargs["executable_path"] = self.settings.playwright_executable_path
                browser = await pw.chromium.launch(**launch_kwargs)
                try:
                    context = await browser.new_context(user_agent=self.settings.user_agent)
                    page = await context.new_page()

                    async def _skip_heavy(route) -> None:
                        if route.request.resource_type in {"image", "media", "font"}:
                            await route.abort()
                        else:
                            await route.continue_()

                    await page.route("**/*", _skip_heavy)
                    resp = await page.goto(
                        url,
                        wait_until="networkidle",
                        timeout=self.settings.playwright_timeout_ms,
                    )
                    if self.settings.playwright_wait_ms > 0:
                        await page.wait_for_timeout(min(1000, self.settings.playwright_wait_ms))
                        remaining = max(0, self.settings.playwright_wait_ms - 1000)
                        if remaining > 0:
                            try:
                                await page.wait_for_function(
                                    """(minLen) => {
                                        const clone = document.body ? document.body.cloneNode(true) : null;
                                        if (!clone) return false;
                                        clone.querySelectorAll('script,style,noscript,svg,header,nav,footer,aside').forEach(el => el.remove());
                                        return (clone.innerText || '').trim().length >= minLen;
                                    }""",
                                    arg=self.settings.js_body_min_chars,
                                    timeout=remaining,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                    html = await page.content()
                    status = resp.status if resp else None
                    final_url = page.url
                finally:
                    await browser.close()

            if is_bot_challenge(status, html, final_url):
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status,
                    content_type="text/html; charset=utf-8",
                    raw_bytes=html.encode("utf-8"),
                    fetch_method="playwright",
                    crawl_status=CrawlStatus.BLOCKED_MANUAL_REQUIRED,
                    error="Anti-bot / CAPTCHA gate detected in browser; upload manually.",
                )

            return FetchResult(
                url=url,
                final_url=final_url,
                status_code=status,
                content_type="text/html; charset=utf-8",
                raw_bytes=html.encode("utf-8"),
                fetch_method="playwright",
                crawl_status=CrawlStatus.FETCHED,
            )
        except Exception as exc:  # noqa: BLE001
            return FetchResult(
                url=url,
                final_url=url,
                fetch_method="playwright",
                crawl_status=CrawlStatus.FAILED,
                error=f"Playwright error: {exc}",
            )
