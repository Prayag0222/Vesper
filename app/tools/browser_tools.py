from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional
from urllib import parse as urllib_parse
import webbrowser

import httpx

from app.tools.browser_session import (
    browser_session,
    focus_chrome_window,
    is_cdp_available,
    is_chrome_running,
    list_chrome_windows,
)

_youtube_cache = []
_launch_last: dict[str, float] = {}
_youtube_query_last: dict[str, float] = {}
_launch_lock = threading.Lock()

_FETCH_MAX_BYTES = 1_048_576
_FETCH_MAX_REDIRECTS = 5
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _dedupe_launch(url: str) -> bool:
    with _launch_lock:
        now = time.monotonic()
        previous = _launch_last.get(url)
        if previous is not None and now - previous < 3.0:
            return True
        _launch_last[url] = now
        return False


def _dedupe_youtube_query(query: str) -> bool:
    key = " ".join(query.casefold().split())
    with _launch_lock:
        now = time.monotonic()
        expired = [
            old_key for old_key, timestamp in _youtube_query_last.items()
            if now - timestamp >= 3.0
        ]
        for old_key in expired:
            del _youtube_query_last[old_key]
        previous = _youtube_query_last.get(key)
        if previous is not None and now - previous < 3.0:
            return True
        _youtube_query_last[key] = now
        return False


def _clear_youtube_query_dedupe(query: str) -> None:
    key = " ".join(query.casefold().split())
    with _launch_lock:
        _youtube_query_last.pop(key, None)


def _youtube_duplicate_result(query: str) -> dict:
    return {
        "ok": True,
        "query": query,
        "browser": "chrome",
        "deduplicated": True,
    }


def _web_fallback_confirmation_result(url: str) -> dict:
    return {
        "ok": False,
        "status": "confirmation_required_for_web_fallback",
        "requires_user_confirmation": True,
        "fallback_url": url,
        "message": (
            "Google Chrome is unavailable. Would you like me to open this in your "
            "default web browser instead?"
        ),
    }


def _open_youtube_search(query: str):
    url = "https://www.youtube.com/results?search_query=" + urllib_parse.quote(query)
    return _open_in_chrome(url)


def _open(url):
    try:
        opened = webbrowser.open(url)
        return {"ok": bool(opened), "url": url}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _find_chrome_executable() -> str:
    candidates = [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
    ]
    if os.name == "nt":
        candidates.extend([
            os.path.join(os.getenv("PROGRAMFILES", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.getenv("PROGRAMFILES(X86)", ""), "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(os.getenv("LOCALAPPDATA", ""), "Google", "Chrome", "Application", "chrome.exe"),
        ])
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return ""


def _chrome_user_data_dir() -> str:
    local_app_data = os.getenv("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    profile_dir = Path(local_app_data) / "VESPER" / "ChromeProfile"
    try:
        profile_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return str(profile_dir)


def open_chrome(url: str = "") -> dict:
    """Open Google Chrome (or focus the active Chrome window and optionally open a URL)."""
    target_url = str(url or "").strip()
    if target_url:
        if "://" not in target_url:
            target_url = "https://" + target_url
        parsed = urllib_parse.urlsplit(target_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return {
                "ok": False,
                "browser": "chrome",
                "cdp_connected": False,
                "url": target_url,
                "error": "Only credential-free HTTP or HTTPS URLs are supported",
            }

    chrome_exe = _find_chrome_executable()
    if not chrome_exe:
        return {
            "ok": False,
            "browser": "chrome",
            "cdp_connected": False,
            "url": target_url,
            "error": "Google Chrome executable was not found",
        }

    if is_chrome_running():
        if browser_session.is_cdp_connected() or is_cdp_available():
            focus_chrome_window()
            if target_url:
                try:
                    browser_session.new_page(url=target_url)
                    focus_chrome_window()
                except Exception:
                    subprocess.Popen([chrome_exe, "--new-tab", target_url], shell=False)
            return {
                "ok": True,
                "browser": "chrome",
                "cdp_connected": True,
                "url": target_url,
                "already_running": True,
            }
        focused = focus_chrome_window()
        if target_url:
            subprocess.Popen([chrome_exe, "--new-tab", target_url], shell=False)
            time.sleep(0.2)
            focus_chrome_window(focused.get("hwnd", 0) if focused.get("ok") else 0)
        return {
            "ok": True,
            "browser": "chrome",
            "cdp_connected": False,
            "url": target_url,
            "already_running": True,
            "mode": "window_uia",
        }

    profile_dir = _chrome_user_data_dir()
    cmd = [
        chrome_exe,
        "--remote-debugging-port=9222",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
    ]
    if target_url:
        cmd.append(target_url)
    try:
        subprocess.Popen(cmd, shell=False)
    except Exception as exc:
        return {
            "ok": False,
            "browser": "chrome",
            "cdp_connected": False,
            "url": target_url,
            "error": str(exc),
        }

    cdp_ok = False
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if is_cdp_available():
            cdp_ok = True
            break
        time.sleep(0.15)
    return {
        "ok": True,
        "browser": "chrome",
        "cdp_connected": cdp_ok,
        "url": target_url,
        "already_running": False,
    }


def _open_in_chrome(url):
    if _dedupe_launch(url):
        return {"ok": True, "url": url, "browser": "chrome", "deduplicated": True}

    if browser_session.is_cdp_connected() or is_cdp_available():
        try:
            browser_session.new_page(url=url)
            focus_chrome_window()
            return {"ok": True, "url": url, "browser": "chrome", "mode": "cdp"}
        except Exception:
            pass

    chrome_exe = _find_chrome_executable()
    if chrome_exe:
        try:
            if is_chrome_running():
                focused = focus_chrome_window()
                subprocess.Popen([chrome_exe, "--new-tab", url], shell=False)
                time.sleep(0.2)
                focus_chrome_window(focused.get("hwnd", 0) if focused.get("ok") else 0)
                return {"ok": True, "url": url, "browser": "chrome", "mode": "window_uia"}
            res = open_chrome(url)
            if res.get("ok"):
                return {
                    "ok": True,
                    "url": url,
                    "browser": "chrome",
                    "cdp_connected": bool(res.get("cdp_connected")),
                }
        except Exception:
            pass

    with _launch_lock:
        _launch_last.pop(url, None)
    return _web_fallback_confirmation_result(url)


def google_search(query: str):
    query = str(query or "").strip()
    if not query:
        return {"ok": False, "error": "Search query is required"}
    url = "https://www.google.com/search?q=" + urllib_parse.quote(query)
    return _open_in_chrome(url)


def open_url(url: str):
    value = str(url or "").strip()
    if not value:
        return {"ok": False, "error": "URL is required"}
    if "://" not in value:
        value = "https://" + value
    return _open_in_chrome(value)


def open_website(query_or_url: str):
    value = str(query_or_url or "").strip()
    if "." in value and "/" not in value and " " not in value:
        return open_url(value)
    return google_search(value)


def search_youtube(query: str, allow_web_fallback: bool = False):
    query = str(query or "").strip()
    if not query:
        return {"ok": False, "error": "YouTube search query is required"}
    if not allow_web_fallback and _dedupe_youtube_query(query):
        return _youtube_duplicate_result(query)
    result = _open_youtube_search(query)
    if (
        isinstance(result, dict)
        and result.get("status") == "confirmation_required_for_web_fallback"
    ):
        if allow_web_fallback:
            return _open(result["fallback_url"])
        _clear_youtube_query_dedupe(query)
    return result


def play_youtube(query: str, allow_web_fallback: bool = False):
    query = str(query or "").strip()
    if not query:
        return {"ok": False, "error": "YouTube query is required"}
    if not allow_web_fallback and _dedupe_youtube_query(query):
        return _youtube_duplicate_result(query)
    result = None
    try:
        url = "https://www.youtube.com/results?search_query=" + urllib_parse.quote(query)
        with urllib.request.urlopen(url, timeout=4) as response:
            html = response.read().decode("utf-8", "ignore")
        global _youtube_cache
        ids = list(dict.fromkeys(re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)))[:5]
        titles = re.findall(r'"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"', html)
        _youtube_cache = [
            {"title": re.sub(r"\\(.)", r"\1", title),
             "url": "https://www.youtube.com/watch?v=" + video_id}
            for video_id, title in zip(ids, titles)
        ]
        for video_id in ids:
            if not any(item["url"].endswith(video_id) for item in _youtube_cache):
                _youtube_cache.append({"title": query,
                                       "url": "https://www.youtube.com/watch?v=" + video_id})
        _youtube_cache = _youtube_cache[:5]
        if _youtube_cache:
            item = _youtube_cache[0]
            result = _open_in_chrome(item["url"])
    except Exception:
        result = None
    if result is None:
        result = _open_youtube_search(query)
    if (
        isinstance(result, dict)
        and result.get("status") == "confirmation_required_for_web_fallback"
    ):
        if allow_web_fallback:
            return _open(result["fallback_url"])
        _clear_youtube_query_dedupe(query)
    return result


def play_cached_video(index):
    global _youtube_cache
    mapping = {"1st": 0, "first": 0, "2nd": 1, "second": 1,
               "3rd": 2, "third": 2}
    position = mapping.get(str(index).lower())
    if position is None or position >= len(_youtube_cache):
        return {"ok": False, "error": "No cached YouTube result at that position"}
    item = _youtube_cache[position]
    return _open_in_chrome(item["url"])


def open_new_tab(url: str = ""):
    from app.tools.browser_adapter import browser_new_tab
    if browser_session.is_cdp_connected() or is_cdp_available() or browser_session.is_started() or list_chrome_windows():
        return browser_new_tab(url=url)
    try:
        import importlib
        pyautogui = importlib.import_module("pyautogui")
        pyautogui.hotkey("ctrl", "t")
        return {"ok": True, "action": "new_tab"}
    except Exception:
        return {"ok": False, "error": "Tab control unavailable"}


def close_tab(tab_index: Optional[int] = None):
    from app.tools.browser_adapter import browser_close_tab
    if browser_session.is_cdp_connected() or is_cdp_available() or browser_session.is_started() or list_chrome_windows():
        return browser_close_tab(tab_index=0 if tab_index is None else int(tab_index))
    try:
        import importlib
        pyautogui = importlib.import_module("pyautogui")
        pyautogui.hotkey("ctrl", "w")
        return {"ok": True, "action": "close_tab"}
    except Exception:
        return {"ok": False, "error": "Tab control unavailable"}


def scroll(direction: str = "down", amount: int = 500):
    direction = str(direction).lower()
    if browser_session.is_cdp_connected() or is_cdp_available() or browser_session.is_started():
        try:
            pages = browser_session.list_pages()
            if pages:
                from app.tools.browser_adapter import browser_scroll
                bounded = max(1, min(3000, int(amount)))
                return browser_scroll(tab_index=0, direction=direction, amount=bounded)
        except Exception:
            pass
    if list_chrome_windows():
        focus_chrome_window()
    try:
        import importlib
        pyautogui = importlib.import_module("pyautogui")
        amount = max(50, min(2000, int(amount)))
        pyautogui.scroll(amount if direction == "up" else -amount)
        return {"ok": True, "direction": direction}
    except Exception:
        return {"ok": False, "error": "Scrolling unavailable"}


def focus_browser():
    if list_chrome_windows():
        focused = focus_chrome_window()
        if focused.get("ok"):
            return {"ok": True, "action": "focus_browser", "browser": "chrome", **focused}
    try:
        import importlib
        pyautogui = importlib.import_module("pyautogui")
        pyautogui.hotkey("alt", "tab")
        return {"ok": True, "action": "focus_browser"}
    except Exception:
        return {"ok": False, "error": "Browser focus unavailable"}


# --------------------------------------------------------------------------- #
# Headless Search & SSRF-Hardened Webpage Fetch
# --------------------------------------------------------------------------- #

def _decode_ddg_url(raw_href: str) -> str:
    href = str(raw_href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    elif href.startswith("/"):
        href = "https://duckduckgo.com" + href
    parts = urllib_parse.urlsplit(href)
    if parts.netloc.endswith("duckduckgo.com") and parts.path.startswith("/l/"):
        qs = urllib_parse.parse_qs(parts.query)
        uddg = qs.get("uddg")
        if uddg:
            href = urllib_parse.unquote(uddg[0])
            parts = urllib_parse.urlsplit(href)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return ""
    if parts.netloc.endswith("duckduckgo.com") and parts.path.startswith("/y.js"):
        return ""
    return href[:1000]


class _DuckDuckGoParser(HTMLParser):
    def __init__(self, max_results: int = 5) -> None:
        super().__init__(convert_charrefs=True)
        self.max_results = max_results
        self.results: list[dict] = []
        self._seen_urls: set[str] = set()
        self._in_title = False
        self._title_tag = ""
        self._title_href = ""
        self._title_buf: list[str] = []
        self._in_snippet = False
        self._snippet_depth = 0
        self._snippet_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        attr_map = dict(attrs)
        classes = set(str(attr_map.get("class") or "").split())
        if tag == "a" and ({"result__a", "result-link"} & classes):
            self._in_title = True
            self._title_tag = tag
            self._title_href = str(attr_map.get("href") or "")
            self._title_buf = []
            return
        if ({"result__snippet", "result-snippet"} & classes):
            self._in_snippet = True
            self._snippet_depth = 1
            self._snippet_buf = []
            return
        if self._in_snippet:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._in_title and tag == self._title_tag:
            self._in_title = False
            title = " ".join("".join(self._title_buf).split())[:300]
            decoded_url = _decode_ddg_url(self._title_href)
            if title and decoded_url and decoded_url not in self._seen_urls and len(self.results) < self.max_results:
                self._seen_urls.add(decoded_url)
                self.results.append({"title": title, "url": decoded_url, "snippet": ""})
            return
        if self._in_snippet:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet = False
                snippet = " ".join("".join(self._snippet_buf).split())[:600]
                if snippet and self.results and not self.results[-1]["snippet"]:
                    self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
        elif self._in_snippet:
            self._snippet_buf.append(data)


def headless_search(query: str, max_results: int = 5) -> dict:
    """Search the web without launching Chrome using DuckDuckGo HTML/Lite."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "query": "", "results": [], "count": 0, "headless": True, "error": "Search query is required"}
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        max_results = 5
    limit = max(1, min(10, int(max_results)))

    endpoints = [
        ("https://html.duckduckgo.com/html/", "post"),
        ("https://lite.duckduckgo.com/lite/", "post"),
    ]
    last_error = ""
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True, headers=_HTTP_HEADERS) as client:
            for endpoint, method in endpoints:
                try:
                    resp = (
                        client.post(endpoint, data={"q": q})
                        if method == "post"
                        else client.get(endpoint, params={"q": q})
                    )
                    if resp.status_code != 200:
                        last_error = f"HTTP {resp.status_code}"
                        continue
                    parser = _DuckDuckGoParser(max_results=limit)
                    parser.feed(resp.text)
                    parser.close()
                    if parser.results:
                        return {
                            "ok": True,
                            "query": q,
                            "results": parser.results[:limit],
                            "count": len(parser.results[:limit]),
                            "headless": True,
                        }
                except Exception as exc:
                    last_error = str(exc)
                    continue
    except Exception as exc:
        return {
            "ok": False,
            "query": q,
            "results": [],
            "count": 0,
            "headless": True,
            "error": str(exc),
        }
    return {
        "ok": True if not last_error else False,
        "query": q,
        "results": [],
        "count": 0,
        "headless": True,
        **({"error": last_error} if last_error else {}),
    }


def _is_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None and not _is_public_ip(mapped):
        return False
    if (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or not addr.is_global
    ):
        return False
    return True


def _validate_ssrf_url(raw_url: str) -> tuple[bool, str, str]:
    value = str(raw_url or "").strip()
    if not value or len(value) > 2000:
        return False, "", "URL is missing or exceeds length limit"
    try:
        parts = urllib_parse.urlsplit(value)
    except ValueError:
        return False, "", "Invalid URL"
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return False, "", "Only HTTP and HTTPS URLs are supported"
    if parts.username or parts.password:
        return False, "", "Credential-bearing URLs are blocked"
    host = parts.hostname.rstrip(".").casefold()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
        return False, "", "Local or internal hostnames are blocked"
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None
    if ip_literal is not None and not _is_public_ip(ip_literal):
        return False, "", "Loopback, private, link-local, or reserved IP addresses are blocked"
    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, "", f"DNS resolution failed: {exc}"
    if not infos:
        return False, "", "DNS resolution returned no addresses"
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0].split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, "", "Resolved address is invalid"
        if not _is_public_ip(addr):
            return False, "", "Target resolves to a blocked non-public IP address"
    return True, value, ""


class _PageTextExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6",
        "br", "section", "article", "header", "footer", "blockquote", "pre",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0:
            if lower == "title":
                self._in_title = True
            elif lower in self._BLOCK_TAGS:
                self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if lower == "title":
            self._in_title = False
        elif self._skip_depth == 0 and lower in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)

    def extracted(self) -> tuple[str, str]:
        title = " ".join("".join(self.title_parts).split())[:300]
        raw = "".join(self.text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        text = "\n".join(line for line in lines if line)
        return title, text


def _read_bounded_response(client, current_url: str) -> tuple[int, dict, bytes, str]:
    stream_fn = getattr(client, "stream", None)
    if callable(stream_fn):
        with stream_fn("GET", current_url) as resp:
            status_code = int(getattr(resp, "status_code", 0))
            headers = getattr(resp, "headers", {}) or {}
            encoding = getattr(resp, "encoding", None) or "utf-8"
            if status_code in {301, 302, 303, 307, 308} or status_code >= 400:
                return status_code, headers, b"", encoding
            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                remaining = _FETCH_MAX_BYTES - total_bytes
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunks.append(chunk[:remaining])
                    total_bytes += remaining
                    break
                chunks.append(chunk)
                total_bytes += len(chunk)
            return status_code, headers, b"".join(chunks), encoding
    resp = client.get(current_url)
    status_code = int(getattr(resp, "status_code", 0))
    headers = getattr(resp, "headers", {}) or {}
    encoding = getattr(resp, "encoding", None) or "utf-8"
    content = getattr(resp, "content", None)
    if content is None:
        text_val = str(getattr(resp, "text", "") or "")
        content = text_val.encode(encoding, errors="replace")
    return status_code, headers, bytes(content[:_FETCH_MAX_BYTES]), encoding


def fetch_webpage(url: str, max_chars: int = 8000) -> dict:
    """Fetch and extract bounded text from a public webpage without launching Chrome."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        max_chars = 8000
    limit = max(500, min(20000, int(max_chars)))

    ok, current_url, err = _validate_ssrf_url(url)
    if not ok:
        return {"ok": False, "url": str(url or ""), "error": err, "headless": True}

    try:
        with httpx.Client(timeout=8.0, follow_redirects=False, headers=_HTTP_HEADERS) as client:
            for hop in range(_FETCH_MAX_REDIRECTS + 1):
                status_code, headers, raw_bytes, encoding = _read_bounded_response(client, current_url)
                if status_code in {301, 302, 303, 307, 308}:
                    location = str(headers.get("location") or headers.get("Location") or "").strip()
                    if not location or hop >= _FETCH_MAX_REDIRECTS:
                        return {
                            "ok": False,
                            "url": current_url,
                            "error": "Too many redirects or invalid redirect target",
                            "headless": True,
                        }
                    next_url = urllib_parse.urljoin(current_url, location)
                    hop_ok, validated_next, hop_err = _validate_ssrf_url(next_url)
                    if not hop_ok:
                        return {
                            "ok": False,
                            "url": next_url,
                            "error": f"Redirect blocked: {hop_err}",
                            "headless": True,
                        }
                    current_url = validated_next
                    continue

                if status_code >= 400:
                    return {
                        "ok": False,
                        "url": current_url,
                        "error": f"HTTP {status_code}",
                        "headless": True,
                    }

                content_type = str(headers.get("content-type") or headers.get("Content-Type") or "").casefold()
                decoded = raw_bytes.decode(encoding, errors="replace")

                if "text/plain" in content_type:
                    title = ""
                    full_text = decoded
                else:
                    extractor = _PageTextExtractor()
                    extractor.feed(decoded)
                    extractor.close()
                    title, full_text = extractor.extracted()

                truncated = len(full_text) > limit
                return {
                    "ok": True,
                    "url": current_url,
                    "title": title,
                    "text": full_text[:limit],
                    "truncated": truncated,
                    "untrusted_page_data": True,
                    "headless": True,
                }
    except Exception as exc:
        return {"ok": False, "url": current_url, "error": str(exc), "headless": True}

    return {"ok": False, "url": current_url, "error": "Too many redirects", "headless": True}


def register_tools(registry) -> None:
    """Register headless search, webpage fetch, open_chrome, and upgraded browser schemas."""
    from app.tools.base import ToolSpec

    def _schema(properties=None, required=None):
        return {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        }

    def _register_or_replace(spec: ToolSpec) -> None:
        if registry.get(spec.name) is not None:
            registry.unregister(spec.name)
        registry.register(spec)

    if registry.get("headless_search") is None:
        registry.register(ToolSpec(
            name="headless_search",
            description="Search the web headlessly without opening Google Chrome and return structured results.",
            parameters=_schema({
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            }, ["query"]),
            handler=headless_search,
            domain="browser",
            risk="read_only",
            keywords=["headless", "web search", "internet", "duckduckgo", "lookup", "research"],
        ))

    if registry.get("fetch_webpage") is None:
        registry.register(ToolSpec(
            name="fetch_webpage",
            description="Fetch and extract bounded text from a public HTTP/HTTPS webpage without opening Chrome.",
            parameters=_schema({
                "url": {"type": "string"},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 20000, "default": 8000},
            }, ["url"]),
            handler=fetch_webpage,
            domain="browser",
            risk="read_only",
            keywords=["fetch", "webpage", "read url", "headless", "article", "extract"],
        ))

    if registry.get("open_chrome") is None:
        registry.register(ToolSpec(
            name="open_chrome",
            description="Launch Google Chrome with CDP or focus the active Chrome window and optionally open a URL.",
            parameters=_schema({"url": {"type": "string", "default": ""}}),
            handler=open_chrome,
            domain="browser",
            risk="normal",
            keywords=["chrome", "open chrome", "google chrome", "browser"],
        ))

    if registry.get("browser_switch_tab") is None:
        from app.tools.browser_adapter import browser_switch_tab
        registry.register(ToolSpec(
            name="browser_switch_tab",
            description="Switch focus to an open browser tab by index or title/URL query.",
            parameters=_schema({
                "tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                "query": {"type": "string", "default": ""},
            }),
            handler=browser_switch_tab,
            domain="browser",
            risk="normal",
            permissions=("desktop.interact",),
            keywords=["switch tab", "change tab", "tab", "chrome"],
        ))

    _register_or_replace(ToolSpec(
        name="search_youtube",
        description="Search YouTube in Chrome (asks confirmation before default-browser fallback if Chrome is unavailable).",
        parameters=_schema({
            "query": {"type": "string"},
            "allow_web_fallback": {"type": "boolean", "default": False},
        }, ["query"]),
        handler=search_youtube,
        domain="browser",
        risk="normal",
        keywords=["youtube", "search youtube", "video"],
    ))

    _register_or_replace(ToolSpec(
        name="play_youtube",
        description="Search and open the top YouTube result in Chrome (asks confirmation before default-browser fallback if Chrome is unavailable).",
        parameters=_schema({
            "query": {"type": "string"},
            "allow_web_fallback": {"type": "boolean", "default": False},
        }, ["query"]),
        handler=play_youtube,
        domain="browser",
        risk="normal",
        keywords=["youtube", "play youtube", "video", "music"],
    ))

    _register_or_replace(ToolSpec(
        name="open_new_tab",
        description="Open a new browser tab (optionally navigating to a URL) inside the active Chrome window.",
        parameters=_schema({"url": {"type": "string", "default": ""}}),
        handler=open_new_tab,
        domain="browser",
        risk="normal",
        permissions=("desktop.interact",),
        keywords=["new tab", "tab", "chrome"],
    ))

    _register_or_replace(ToolSpec(
        name="close_tab",
        description="Close the active or indexed browser tab.",
        parameters=_schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29}}),
        handler=close_tab,
        domain="browser",
        risk="normal",
        permissions=("desktop.interact",),
        keywords=["close tab", "tab", "chrome"],
    ))
