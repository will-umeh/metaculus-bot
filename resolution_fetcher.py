"""Fetch readable content from URLs named in a question's resolution criteria.

Safely extracts HTTP(S) URLs from resolution_criteria, fine_print, and
background_info, fetches up to MAX_URLS pages with short timeouts and byte
caps, strips HTML boilerplate, and returns a concise section for forecasters.
Always fails open: network errors, 403s, or binary/JS-only pages are skipped.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from html.parser import HTMLParser
from typing import Iterable
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; MetaculusForecastBot/1.0; +https://github.com/will-umeh/metaculus-bot)"
REQUEST_TIMEOUT_S = 8
MAX_RESPONSE_BYTES = 300_000
MAX_CHARS_PER_URL = 2_400
MAX_TOTAL_CHARS = 6_000
MAX_URLS = 3

SKIP_HOSTS = {
    "metaculus.com",
    "www.metaculus.com",
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "::1",
}

SKIP_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".tar",
    ".mp4",
    ".mp3",
    ".wav",
    ".mov",
    ".exe",
    ".dmg",
)

# Matches markdown links [label](url) and bare http(s) URLs.
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\((https?://[^\s)]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor that ignores boilerplate tags."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "iframe"}
    _BLOCK_TAGS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "td", "th"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned + " ")

    def get_text(self) -> tuple[str, str]:
        title = " ".join(self.title_parts).strip()
        raw = "".join(self.text_parts)
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        non_empty = [line for line in lines if line]
        return title, "\n".join(non_empty)


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?\"')>]}")


def _is_safe_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in SKIP_HOSTS or host.endswith(".local"):
        return False
    path_lower = (parsed.path or "").lower()
    if any(path_lower.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    # Reject direct private/loopback IP literals.
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


def extract_resolution_urls(
    resolution_criteria: str | None = "",
    fine_print: str | None = "",
    background_info: str | None = "",
    max_urls: int = MAX_URLS,
) -> list[str]:
    """Extract deduplicated public URLs, prioritizing resolution_criteria and fine_print."""
    seen: set[str] = set()
    urls: list[str] = []
    # Prioritize resolution_criteria, then fine_print, then background_info.
    for text in (resolution_criteria or "", fine_print or "", background_info or ""):
        candidates: list[str] = []
        candidates.extend(_MD_LINK_RE.findall(text))
        candidates.extend(_BARE_URL_RE.findall(text))
        for raw in candidates:
            url = _clean_url(raw)
            if url in seen:
                continue
            if not _is_safe_public_url(url):
                continue
            seen.add(url)
            urls.append(url)
            if len(urls) >= max_urls:
                return urls
    return urls


def html_to_readable_text(html: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def _wikipedia_api_fallback(url: str, timeout: int = REQUEST_TIMEOUT_S) -> str | None:
    """Use Wikipedia's REST summary API for en.wikipedia.org URLs (fast and clean)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host.endswith("wikipedia.org") or not parsed.path.startswith("/wiki/"):
        return None
    slug = parsed.path.removeprefix("/wiki/").split("#")[0]
    if not slug or ":" in slug:
        return None
    api_url = f"https://{host}/api/rest_v1/page/summary/{slug}"
    try:
        resp = requests.get(
            api_url,
            headers={"User-Agent": "MetaculusForecastBot/1.0 (https://github.com/will-umeh/metaculus-bot)"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        title = data.get("title") or slug
        extract = (data.get("extract") or "").strip()
        if extract:
            return f"Title: {title}\n{extract}"
    except Exception:
        return None
    return None


def fetch_url_text(
    url: str,
    timeout: int = REQUEST_TIMEOUT_S,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_chars: int = MAX_CHARS_PER_URL,
) -> str | None:
    """Fetch a single URL safely and return readable text, or None on failure."""
    if not _is_safe_public_url(url):
        return None

    # Fast clean path for Wikipedia articles.
    wiki_text = _wikipedia_api_fallback(url, timeout=timeout)
    if wiki_text:
        return wiki_text[:max_chars]

    try:
        with requests.get(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain,text/csv,application/json;q=0.9,*/*;q=0.1",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=timeout,
            stream=True,
            allow_redirects=True,
        ) as resp:
            if resp.status_code >= 400:
                logger.info("Resolution source %s returned HTTP %s (skipping)", url, resp.status_code)
                return None
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if content_type and not any(
                t in content_type for t in ("text/", "json", "xml", "html", "csv")
            ):
                logger.info("Resolution source %s has non-text content-type %s", url, content_type)
                return None

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16_384):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total >= max_bytes:
                    break
            raw_bytes = b"".join(chunks)[:max_bytes]
            encoding = resp.encoding or "utf-8"
            body = raw_bytes.decode(encoding, errors="replace")
    except Exception as e:
        logger.info("Resolution source %s fetch failed (%s: %s)", url, type(e).__name__, str(e)[:120])
        return None

    if "html" in content_type or "<html" in body[:500].lower():
        title, text = html_to_readable_text(body)
        combined = f"Title: {title}\n{text}" if title else text
    else:
        combined = body.strip()

    # Ignore near-empty or JS-wall stubs.
    if len(combined.strip()) < 80:
        return None
    lower_head = combined[:400].lower()
    if any(
        marker in lower_head
        for marker in ("enable javascript", "just a moment...", "access denied", "captcha")
    ) and len(combined) < 600:
        return None

    return combined[:max_chars].strip()


def fetch_resolution_sources_for_texts(
    resolution_criteria: str | None = "",
    fine_print: str | None = "",
    background_info: str | None = "",
    max_urls: int = MAX_URLS,
    max_total_chars: int = MAX_TOTAL_CHARS,
) -> str:
    """Fetch and format readable content from URLs found in the question's text."""
    urls = extract_resolution_urls(
        resolution_criteria=resolution_criteria,
        fine_print=fine_print,
        background_info=background_info,
        max_urls=max_urls,
    )
    if not urls:
        return ""

    sections: list[str] = []
    used_chars = 0
    for url in urls:
        remaining = max_total_chars - used_chars
        if remaining < 200:
            break
        text = fetch_url_text(url, max_chars=min(MAX_CHARS_PER_URL, remaining))
        if not text:
            continue
        block = f"### Source: {url}\n{text}"
        sections.append(block)
        used_chars += len(block)

    if not sections:
        return ""
    return "## Resolution Source Content (Fetched Live)\n\n" + "\n\n".join(sections)


def fetch_resolution_sources(question) -> str:
    """Convenience wrapper taking a MetaculusQuestion-like object."""
    try:
        return fetch_resolution_sources_for_texts(
            resolution_criteria=getattr(question, "resolution_criteria", "") or "",
            fine_print=getattr(question, "fine_print", "") or "",
            background_info=getattr(question, "background_info", "") or "",
        )
    except Exception as e:
        logger.warning("Resolution source fetching failed unexpectedly: %s", e)
        return ""
