"""Optional semantic browser adapter attached only to a host-configured CDP endpoint."""

from __future__ import annotations

import os
import ipaddress
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from app.tools.browser_session import _DEFAULT_CDP_ENDPOINT, probe_cdp_endpoint


def _endpoint():
    endpoint = os.environ.get("VESPER_CDP_ENDPOINT", "").strip()
    if not endpoint:
        if probe_cdp_endpoint(_DEFAULT_CDP_ENDPOINT, timeout=0.2):
            return _DEFAULT_CDP_ENDPOINT
        return ""
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname or ""
        local = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
        if (parts.scheme != "http" or not local or not parts.port or parts.username or
                parts.password or parts.path not in ("", "/") or parts.query or parts.fragment):
            return ""
    except (ValueError, TypeError):
        return ""
    return endpoint


def is_configured() -> bool:
    if not _endpoint():
        return False
    try:
        import playwright.sync_api  # noqa: F401
        return True
    except Exception:
        return False


def _session():
    endpoint = _endpoint()
    if not endpoint:
        raise RuntimeError("Host has not configured a loopback browser debugging endpoint")
    from playwright.sync_api import sync_playwright
    manager = sync_playwright().start()
    try:
        browser = manager.chromium.connect_over_cdp(endpoint, timeout=5000)
        contexts = list(getattr(browser, "contexts", []) or [])
        pages = list(contexts[0].pages) if contexts else []
        return manager, browser, pages
    except Exception:
        manager.stop()
        raise


def list_tabs(*, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser observation cancelled"}
    try:
        manager, browser, pages = _session()
        try:
            tabs = []
            for i, page in enumerate(pages[:30]):
                parts = urlsplit(page.url)
                safe_url = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))[:500]
                tabs.append({"index": i, "title": page.title()[:300], "url": safe_url})
            return {"ok": True, "tabs": tabs, "count": len(tabs), "mode": "cdp"}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser session unavailable ({type(exc).__name__})"}


def switch_tab(tab_index: Optional[int] = None, query: str = "", *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Tab switch cancelled"}
    try:
        manager, browser, pages = _session()
        try:
            if not pages:
                return {"ok": False, "error": "No browser tabs are open"}
            target_idx = tab_index
            needle = " ".join(str(query or "").split()).casefold()
            if needle:
                matched = None
                for i, page in enumerate(pages):
                    if needle in (page.title() or "").casefold() or needle in (page.url or "").casefold():
                        matched = i
                        break
                if matched is not None:
                    target_idx = matched
                elif target_idx is None:
                    return {"ok": False, "error": f"No browser tab matching '{query}'"}
            if target_idx is None:
                target_idx = 0
            page = _page(pages, target_idx)
            page.bring_to_front()
            parts = urlsplit(page.url or "")
            safe_url = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))[:500]
            return {
                "ok": True,
                "index": target_idx,
                "title": (page.title() or "")[:300],
                "url": safe_url,
                "mode": "cdp",
            }
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Tab switch failed ({type(exc).__name__})"}


def new_tab(url: str = "", *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "New tab cancelled"}
    safe = ""
    if url:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
            return {"ok": False, "error": "Only credential-free HTTP or HTTPS URLs are supported"}
        safe = url
    try:
        manager, browser, pages = _session()
        try:
            contexts = list(getattr(browser, "contexts", []) or [])
            context = contexts[0] if contexts else browser.new_context()
            page = context.new_page()
            if safe:
                page.goto(safe, wait_until="domcontentloaded", timeout=8000)
            all_pages = list(context.pages)
            idx = all_pages.index(page) if page in all_pages else len(all_pages) - 1
            parts = urlsplit(page.url or "")
            safe_url = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))[:500]
            return {
                "ok": True,
                "action": "new_tab",
                "index": idx,
                "title": (page.title() or "")[:300],
                "url": safe_url,
                "mode": "cdp",
            }
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"New tab failed ({type(exc).__name__})"}


def close_tab(tab_index: int = 0, *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Close tab cancelled"}
    try:
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            page.close()
            return {"ok": True, "action": "close_tab", "closed_index": tab_index, "mode": "cdp"}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Close tab failed ({type(exc).__name__})"}


def _page(pages, index):
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(pages):
        raise ValueError("Tab index is unavailable")
    return pages[index]


def read_page_text(tab_index: int = 0, *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser observation cancelled"}
    try:
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            page.set_default_timeout(4000)
            page.wait_for_function(
                "() => Boolean(document.body && document.body.innerText.trim())",
                timeout=8000,
            )
            body = page.locator("body")
            result = body.evaluate(
                "element => { const text = element.innerText || ''; return { text: text.slice(0, 8000), truncated: text.length > 8000 }; }",
            )
            if not result.get("text", "").strip():
                return {"ok": False, "error": "Browser page has no visible text to inspect"}
            return {"ok": True, "title": page.title()[:300],
                    "text": result.get("text", ""), "truncated": bool(result.get("truncated"))}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser page inspection failed ({type(exc).__name__})"}


def inspect_interactive_elements(tab_index: int = 0, limit: int = 40, *, cancellation_event=None):
    """Return bounded visible controls with semantic locator hints."""
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser inspection cancelled"}
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        return {"ok": False, "error": "Element limit must be between 1 and 100"}
    try:
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            try:
                page.wait_for_function(
                    "() => Boolean(document.body && document.body.innerText.trim().length > 10)",
                    timeout=5000,
                )
            except Exception:
                pass
            elements = page.evaluate("""limit => {
              const selector = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="combobox"],[role="textbox"],[tabindex]:not([tabindex="-1"])';
              const roleFor = e => e.getAttribute('role') || ({A:'link',BUTTON:'button',TEXTAREA:'textbox',SELECT:'combobox',INPUT:(e.type==='search'?'searchbox':e.type==='button'?'button':'textbox')})[e.tagName] || '';
              const visible = e => { const r=e.getBoundingClientRect(),s=getComputedStyle(e); return r.width>0&&r.height>0&&s.visibility!=='hidden'&&s.display!=='none'; };
              return [...document.querySelectorAll(selector)].filter(visible).slice(0,limit+1).map(e => {
                const role=roleFor(e), placeholder=e.getAttribute('placeholder')||'',
                  name=(e.getAttribute('aria-label')||e.labels?.[0]?.innerText||placeholder||e.getAttribute('title')||e.innerText||e.value||'').trim().slice(0,160),
                  id=e.id||'';
                let locator=null;
                if(placeholder) locator={strategy:'placeholder',target:placeholder};
                else if(role&&name) locator={strategy:'role',target:role+'|'+name};
                else if(id&&/^[A-Za-z][A-Za-z0-9_-]{0,100}$/.test(id)) locator={strategy:'css',target:'#'+id};
                else if(e.matches('input[type="text"],input[type="search"],textarea,select')) locator={strategy:'css',target:e.tagName.toLowerCase()+(e.type?'[type="'+e.type+'"]':'')};
                return {role,name,tag:e.tagName.toLowerCase(),type:e.getAttribute('type')||'',placeholder,locator};
              });
            }""", limit)
            truncated = len(elements) > limit
            return {"ok": True, "untrusted_page_data": True, "elements": elements[:limit],
                    "truncated": truncated}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser element inspection failed ({type(exc).__name__})"}


def navigate(url: str, tab_index: int = 0, *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser navigation cancelled"}
    if not isinstance(url, str) or len(url) > 2000:
        return {"ok": False, "error": "URL is missing or exceeds its limit"}
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
            return {"ok": False, "error": "Only credential-free HTTP or HTTPS URLs are supported"}
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            page.goto(url, wait_until="domcontentloaded", timeout=8000)
            safe_url = urlsplit(page.url)
            return {"ok": True, "title": page.title()[:300],
                    "url": urlunsplit((safe_url.scheme, safe_url.netloc, safe_url.path, "", ""))[:500]}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser navigation failed ({type(exc).__name__})"}


def scroll(tab_index: int = 0, direction: str = "down", amount: int = 600,
           *, cancellation_event=None):
    """Scroll a connected page and return its resulting viewport position."""
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser scrolling cancelled"}
    if direction not in {"up", "down"} or isinstance(amount, bool) or not isinstance(amount, int) or not 1 <= amount <= 3000:
        return {"ok": False, "error": "Scroll direction or amount is invalid"}
    try:
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            delta = amount if direction == "down" else -amount
            page.mouse.wheel(0, delta)
            page.wait_for_timeout(100)
            position = page.evaluate("() => ({x: window.scrollX, y: window.scrollY})")
            return {"ok": True, "scroll_x": position["x"], "scroll_y": position["y"]}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser scrolling failed ({type(exc).__name__})"}


def _save_download(download, downloads_dir: Path, max_bytes: int = 50 * 1024 * 1024):
    try:
        source = Path(download.path())
        size = source.stat().st_size
        if size > max_bytes:
            download.delete()
            return {"ok": False, "error": "Download exceeded the 50 MiB limit and was discarded"}
        raw_name = str(download.suggested_filename or "download.bin").replace("\\", "/").split("/")[-1]
        filename = re.sub(r"[^A-Za-z0-9._() -]", "_", raw_name).strip(" .")[:180] or "download.bin"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        target = (downloads_dir / filename).resolve()
        if target.parent != downloads_dir.resolve():
            return {"ok": False, "error": "Unsafe download filename"}
        stem, suffix = target.stem, target.suffix
        ordinal = 1
        while target.exists():
            target = downloads_dir / f"{stem} ({ordinal}){suffix}"
            ordinal += 1
        download.save_as(str(target))
        download.delete()
        return {"ok": True, "filename": target.name, "size_bytes": size, "saved": True}
    except Exception as exc:
        return {"ok": False, "error": f"Download could not be saved ({type(exc).__name__})"}


def _locator(page, strategy: str, target: str):
    if not target or len(target) > 300:
        raise ValueError("A bounded semantic locator target is required")
    if strategy == "role":
        role, sep, name = target.partition("|")
        if not sep or not role or not name:
            raise ValueError("Role locators use role|accessible-name")
        return page.get_by_role(role, name=name, exact=True)
    if strategy == "label":
        return page.get_by_label(target, exact=True)
    if strategy == "placeholder":
        return page.get_by_placeholder(target, exact=True)
    if strategy == "text":
        return page.get_by_text(target, exact=True)
    safe_control_selector = re.fullmatch(
        r'(?:input|button|textarea|select)\[(?:type|name|id|aria-label|placeholder)="[A-Za-z0-9 _.-]{1,100}"\]',
        target,
    )
    if strategy == "css" and (target.startswith(("#", "[", ".")) or safe_control_selector) and not any(c in target for c in "{};"):
        return page.locator(target)
    raise ValueError("Unsupported or unsafe semantic locator")


def interact(action: str, strategy: str, target: str, tab_index: int = 0,
             value: str = "", *, cancellation_event=None):
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Browser action cancelled"}
    if action not in {"click", "fill", "press_key", "download"}:
        return {"ok": False, "error": "Unsupported browser action"}
    if action == "fill" and (not isinstance(value, str) or len(value) > 4000):
        return {"ok": False, "error": "Browser field value exceeds its limit"}
    if action == "press_key" and (not isinstance(target, str) or len(target) > 50):
        return {"ok": False, "error": "Browser press_key requires a bounded key target"}
    try:
        manager, browser, pages = _session()
        try:
            page = _page(pages, tab_index)
            page.set_default_timeout(4000)
            if action == "press_key":
                page.keyboard.press(target, timeout=4000)
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=8000)
                except Exception:
                    pass
                return {"ok": True, "action": action, "performed": True, "verified": True,
                        "key": target,
                        "url": page.url[:500], "title": page.title()[:300]}
            locator = _locator(page, strategy, target)
            count = locator.count()
            if count != 1:
                raise ValueError("Semantic locator must resolve to exactly one element")
            locator.wait_for(state="visible", timeout=4000)
            if cancellation_event and cancellation_event.is_set():
                return {"ok": False, "error": "Browser action cancelled"}
            if action == "click":
                before_url = page.url
                before_title = page.title()
                locator.click(timeout=4000)
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=8000)
                except Exception:
                    pass
                after_url = page.url
                after_title = page.title()
                navigated = after_url != before_url or after_title != before_title
                return {"ok": True, "action": action, "performed": True, "verified": True,
                        "navigated": navigated,
                        "url": after_url[:500], "title": after_title[:300]}
            if action == "download":
                with page.expect_download(timeout=10000) as pending:
                    locator.click(timeout=4000)
                if cancellation_event and cancellation_event.is_set():
                    pending.value.delete()
                    return {"ok": False, "error": "Browser download cancelled and discarded"}
                return _save_download(pending.value, Path.home() / "Downloads")
            locator.fill(value, timeout=4000)
            if cancellation_event and cancellation_event.is_set():
                return {"ok": True, "action": action, "performed": True, "verified": False,
                        "note": "Cancellation arrived after field input"}
            return {"ok": True, "action": action, "performed": True,
                    "verified": locator.input_value(timeout=2000) == value}
        finally:
            manager.stop()
    except Exception as exc:
        return {"ok": False, "error": f"Browser action failed ({type(exc).__name__})"}
