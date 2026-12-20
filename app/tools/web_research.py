"""Lightweight web research capability — no browser required.

VESPER can search the internet, visit websites, and extract readable text
using plain HTTP requests. This works immediately without Playwright, CDP
endpoints, or a running Chrome instance — ideal for research, fact-finding,
and gathering information from the web.

All fetching is bounded (timeouts, size limits, same-domain crawling) and
page content is treated as untrusted data.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urljoin, urlparse, urlsplit, urlunsplit

import httpx
from html.parser import HTMLParser

logger = logging.getLogger(__name__)

# Bounded limits
DEFAULT_REQUEST_TIMEOUT = 15.0
MAX_REQUEST_TIMEOUT = 60.0
MAX_PAGE_BYTES = 2_000_000  # 2 MiB per page
MAX_SEARCH_RESULTS = 10
MAX_RESEARCH_PAGES = 5
USER_AGENT = "VESPER/1.0 (web research; contact: local)"


class _TextExtractor(HTMLParser):
    """Extract readable text from HTML, dropping scripts/styles/tags."""

    def __init__(self):
        super().__init__()
        self._text: list[str] = []
        self._skip = 0
        self._in_pre = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "iframe", "nav", "footer", "header"}:
            self._skip += 1
        elif tag in {"p", "div", "article", "section", "h1", "h2", "h3", "h4",
                     "li", "tr", "br"}:
            self._text.append("\n")
        elif tag == "pre":
            self._in_pre = True
            self._text.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "iframe", "nav", "footer", "header"}:
            self._skip = max(0, self._skip - 1)
        elif tag == "pre":
            self._in_pre = False
            self._text.append("\n")

    def handle_data(self, data):
        if self._skip > 0:
            return
        if not self._in_pre:
            data = re.sub(r"\s+", " ", data)
        if data.strip():
            self._text.append(data)

    def get_text(self) -> str:
        text = "".join(self._text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()


@dataclass
class WebResult:
    url: str
    title: str
    text: str
    snippet: str
    fetched_at: float
    status: int
    error: Optional[str] = None


class WebResearcher:
    """Search the web, visit pages, and extract readable text."""

    def __init__(self, *, timeout: float = DEFAULT_REQUEST_TIMEOUT,
                 max_pages: int = MAX_RESEARCH_PAGES,
                 max_bytes: int = MAX_PAGE_BYTES):
        self.timeout = max(5.0, min(float(timeout), MAX_REQUEST_TIMEOUT))
        self.max_pages = max(1, min(int(max_pages), MAX_RESEARCH_PAGES))
        self.max_bytes = max(10_000, min(int(max_bytes), MAX_PAGE_BYTES))
        self._client = httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        self._lock = threading.Lock()
        self._visited: set[str] = set()

    # -- public API -----------------------------------------------------

    def search(self, query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[dict]:
        """Search the web using DuckDuckGo HTML (no API key required).

        Returns a list of {title, url, snippet} dicts.
        """
        max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        try:
            resp = self._client.get(
                "https://duckduckgo.com/html/",
                params={"q": query},
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("Web search failed for %r: %s", query, exc)
            return [{"error": f"Search failed: {exc}"}]

        results = self._parse_duckduckgo_results(resp.text, max_results)
        return results

    @staticmethod
    def _parse_duckduckgo_results(html: str, max_results: int) -> list[dict]:
        """Parse DuckDuckGo HTML result page into {title, url, snippet} list."""
        results: list[dict] = []
        # DuckDuckGo results are in .result divs with .result__a links and .result__snippet
        result_blocks = re.findall(
            r'<div class="result[^"]*">(.*?)</div>\s*</div>',
            html, re.S | re.I,
        )
        for block in result_blocks[:max_results * 2]:
            title_match = re.search(
                r'<a rel="nofollow" class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                block, re.S | re.I,
            )
            snippet_match = re.search(
                r'<a class="result__snippet"[^>]*>(.*?)</a>',
                block, re.S | re.I,
            )
            if not title_match:
                continue
            url = title_match.group(1)
            title = re.sub(r"<[^>]+>", "", title_match.group(2)).strip()
            snippet = re.sub(r"<[^>]+>", "", snippet_match.group(1)).strip() if snippet_match else ""
            # DuckDuckGo redirect URLs start with //duckduckgo.com/l/?uddg=
            if url.startswith("//duckduckgo.com/l/?"):
                from urllib.parse import parse_qs, urlsplit
                qs = parse_qs(urlsplit("https:" + url).query)
                if "uddg" in qs:
                    url = qs["uddg"][0]
            if title and url:
                results.append({
                    "title": re.sub(r"\s+", " ", title),
                    "url": url,
                    "snippet": re.sub(r"\s+", " ", snippet),
                })
        if not results:
            # Fallback: try a more lenient regex for any result links
            for match in re.finditer(
                r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                html, re.S | re.I,
            ):
                url = match.group(1)
                title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
                if title and url:
                    results.append({
                        "title": re.sub(r"\s+", " ", title),
                        "url": url,
                        "snippet": "",
                    })
                if len(results) >= max_results:
                    break
        return results[:max_results]

    def visit(self, url: str) -> WebResult:
        """Fetch a URL and extract readable text."""
        url = str(url).strip()
        if not url:
            return WebResult(url=url, title="", text="", snippet="",
                            fetched_at=time.time(), status=0,
                            error="Empty URL")

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return WebResult(url=url, title="", text="", snippet="",
                            fetched_at=time.time(), status=0,
                            error="Only HTTP/HTTPS URLs are supported")

        with self._lock:
            if url in self._visited:
                return WebResult(url=url, title="", text="", snippet="",
                                fetched_at=time.time(), status=0,
                                error="Already visited (avoid loops)")
            self._visited.add(url)

        try:
            resp = self._client.get(url)
            status = resp.status_code
            if status >= 400:
                return WebResult(url=url, title="", text="", snippet="",
                                fetched_at=time.time(), status=status,
                                error=f"HTTP {status}")
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            return WebResult(url=url, title="", text="", snippet="",
                            fetched_at=time.time(), status=0,
                            error=f"Fetch failed: {exc}")

        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type.lower():
            # Non-HTML: return raw (bounded)
            raw = resp.content[: self.max_bytes]
            try:
                text = raw.decode("utf-8", errors="replace")
            except Exception:
                text = raw.decode("latin-1", errors="replace")
            return WebResult(url=url, title="", text=text, snippet=text[:200],
                            fetched_at=time.time(), status=status)

        html = resp.text[: self.max_bytes]
        extractor = _TextExtractor()
        extractor.feed(html)
        plain_text = extractor.get_text()

        # Title
        title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        title = title_match.group(1).strip() if title_match else ""
        title = re.sub(r"\s+", " ", title)

        snippet = plain_text[:300]
        return WebResult(
            url=url,
            title=title,
            text=plain_text[: self.max_bytes],
            snippet=snippet,
            fetched_at=time.time(),
            status=status,
        )

    def research(self, topic: str, max_pages: Optional[int] = None) -> dict:
        """Multi-step research: search → visit top results → synthesize.

        Returns a dict with {topic, search_results, pages, summary, error}.
        """
        max_pages = max(1, min(int(max_pages or self.max_pages), MAX_RESEARCH_PAGES))
        topic = str(topic or "").strip()
        if not topic:
            return {"ok": False, "error": "Research topic is required"}

        # Step 1: search
        search_results = self.search(topic, max_results=max_pages * 2)
        if search_results and "error" in search_results[0]:
            return {"ok": False, "error": search_results[0]["error"],
                    "topic": topic}

        # Step 2: visit top results
        pages = []
        for result in search_results[:max_pages]:
            url = result.get("url", "")
            if not url:
                continue
            page = self.visit(url)
            pages.append({
                "url": page.url,
                "title": page.title,
                "snippet": page.snippet,
                "text": page.text[:2000],  # bounded per page in research
                "status": page.status,
                "error": page.error,
            })

        # Step 3: synthesize a summary from page snippets + text
        summary_parts = []
        for page in pages:
            if page["error"]:
                continue
            if page["snippet"]:
                summary_parts.append(f"From {page['title']} ({page['url']}): {page['snippet']}")
            elif page["text"]:
                summary_parts.append(f"From {page['title']} ({page['url']}): {page['text'][:500]}")

        summary = "\n\n".join(summary_parts) if summary_parts else \
            "No readable content could be extracted from search results."

        return {
            "ok": True,
            "topic": topic,
            "search_results": search_results[:max_pages],
            "pages": pages,
            "summary": summary[:5000],  # bounded summary
            "page_count": len([p for p in pages if not p["error"]]),
        }

    def close(self) -> None:
        self._client.close()


# Module-level default
_default_researcher: Optional[WebResearcher] = None


def default_researcher() -> WebResearcher:
    global _default_researcher
    if _default_researcher is None:
        _default_researcher = WebResearcher()
    return _default_researcher


# Convenience functions
def web_search(query: str, max_results: int = 10) -> list[dict]:
    return default_researcher().search(query, max_results=max_results)


def visit_url(url: str) -> WebResult:
    return default_researcher().visit(url)


def research_topic(topic: str, max_pages: int = 5) -> dict:
    return default_researcher().research(topic, max_pages=max_pages)
