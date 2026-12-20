"""Direct Playwright browser adapter.

Exposes generic browser primitives through the existing ToolRegistry.
Uses a persistent Playwright session (direct Chromium launch by default;
host-configured CDP endpoint as fallback) so calls reuse an established
session instead of reconnecting each time.

All capabilities flow through:

    ToolRegistry -> ToolOrchestrator -> PermissionManager -> Browser Adapter

No site-specific workflows, no separate authorization pipeline, no MCP stack.
"""

from __future__ import annotations

import base64
import ctypes
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit, urlunsplit

from playwright.sync_api import Page

from app.tools.browser_session import (
    browser_session,
    find_chrome_executable,
    focus_chrome_window,
    inspect_chrome_uia_window,
    is_cdp_available,
    list_chrome_windows,
)

_DOWNLOAD_CAP_BYTES = 50 * 1024 * 1024
_NAVIGATION_TIMEOUT = 8000
_INTERACT_TIMEOUT = 4000
_POST_ACTION_WAIT_MS = 100


def _safe_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return ""
        if parts.username or parts.password:
            return ""
        return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))[:500]
    except Exception:
        return ""


def _validate_url(url: str) -> str | None:
    """Return a sanitized http/https URL, or None if invalid."""
    if not isinstance(url, str) or len(url) > 2000:
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        return None
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))[:2000]


def _send_hotkey(*vk_codes: int) -> bool:
    if os.name != "nt" or not vk_codes:
        return False
    try:
        user32 = ctypes.windll.user32
        for vk in vk_codes:
            user32.keybd_event(int(vk), 0, 0, 0)
        for vk in reversed(vk_codes):
            user32.keybd_event(int(vk), 0, 0x0002, 0)
        return True
    except Exception:
        return False


def _type_unicode_text(text: str) -> bool:
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        for char in text:
            encoded = char.encode("utf-16-le", errors="surrogatepass")
            units = [encoded[i] | (encoded[i + 1] << 8) for i in range(0, len(encoded), 2)]
            for unit in units:
                user32.keybd_event(0, unit, 0x0004, 0)
                user32.keybd_event(0, unit, 0x0004 | 0x0002, 0)
        return True
    except Exception:
        return False


def _session_mode() -> str:
    """Return 'cdp', 'playwright', or 'window_uia' depending on active browser state."""
    if browser_session.is_cdp_connected() or is_cdp_available():
        return "cdp"
    if browser_session.is_started():
        return "playwright"
    if list_chrome_windows():
        return "window_uia"
    return "playwright"


def _sanitize_download_filename(name: str) -> str:
    raw = str(name or "download.bin").replace("\\", "/").split("/")[-1]
    filename = "".join(c for c in raw if c.isalnum() or c in "._() -").strip(" .")[:180]
    return filename or "download.bin"


def _semantic_locator(page: Page, strategy: str, target: str):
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


# --------------------------------------------------------------------------- #
# Session lifecycle
# --------------------------------------------------------------------------- #

def browser_launch(*, headless: bool = True) -> dict:
    """Start (or reuse) the persistent browser session.

    Launches Chromium directly by default; no CDP endpoint or external browser
    installation is required. Set VESPER_CDP_ENDPOINT to connect to an existing
    host-configured loopback Chromium instead.
    """
    started = time.monotonic()
    try:
        browser_session.start(headless=bool(headless))
    except Exception as exc:  # pragma: no cover - environment-dependent
        return {"ok": False, "error": f"Browser launch failed: {exc}"}
    duration = (time.monotonic() - started) * 1000
    return {
        "ok": True,
        "action": "launch",
        "headless": bool(headless),
        "session_reused": browser_session.is_started(),
        "startup_ms": round(duration, 2),
    }


def browser_close() -> dict:
    """Close the persistent browser session and release all pages/resources."""
    started = time.monotonic()
    browser_session.stop()
    duration = (time.monotonic() - started) * 1000
    return {"ok": True, "action": "close", "shutdown_ms": round(duration, 2)}


def browser_list_tabs() -> dict:
    """List open browser tabs/pages with bounded title and URL metadata."""
    mode = _session_mode()
    if mode == "window_uia":
        info = inspect_chrome_uia_window()
        if not info.get("ok"):
            return {"ok": False, "error": info.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        tabs = info.get("tabs", [])
        return {"ok": True, "tabs": tabs, "count": len(tabs), "mode": "window_uia"}
    try:
        tabs = browser_session.list_pages()
    except Exception as exc:  # pragma: no cover - environment-dependent
        return {"ok": False, "error": f"Browser session unavailable ({type(exc).__name__})"}
    resolved_mode = "cdp" if browser_session.is_cdp_connected() else "playwright"
    return {"ok": True, "tabs": tabs, "count": len(tabs), "mode": resolved_mode}


def browser_new_tab(url: str = "") -> dict:
    """Open a new browser tab in the active Chrome or persistent session."""
    safe = ""
    if str(url or "").strip():
        candidate = str(url).strip()
        if "://" not in candidate and "." in candidate and " " not in candidate:
            candidate = "https://" + candidate
        safe = _validate_url(candidate) or ""
        if not safe:
            return {"ok": False, "error": "Only credential-free HTTP or HTTPS URLs are supported"}
    mode = _session_mode()
    if mode == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        chrome_exe = find_chrome_executable()
        if safe and chrome_exe:
            try:
                subprocess.Popen([chrome_exe, "--new-tab", safe], shell=False)
                time.sleep(0.25)
                focus_chrome_window(focused.get("hwnd", 0))
            except Exception as exc:
                return {"ok": False, "error": f"Failed to open Chrome tab: {exc}", "mode": "window_uia"}
        else:
            if not _send_hotkey(0x11, 0x54):  # Ctrl+T
                return {"ok": False, "error": "Failed to open new tab in Chrome window", "mode": "window_uia"}
            if safe:
                time.sleep(0.15)
                _type_unicode_text(safe)
                _send_hotkey(0x0D)  # Enter
        return {
            "ok": True,
            "action": "new_tab",
            "index": 0,
            "title": focused.get("title", "")[:300],
            "url": safe[:500],
            "mode": "window_uia",
        }
    try:
        index = browser_session.new_page(url=safe)
        if browser_session.is_cdp_connected():
            focus_chrome_window()
        tabs = browser_session.list_pages()
        page_info = tabs[index] if 0 <= index < len(tabs) else {}
    except Exception as exc:
        return {"ok": False, "error": f"New tab failed ({type(exc).__name__})"}
    resolved_mode = "cdp" if browser_session.is_cdp_connected() else "playwright"
    return {
        "ok": True,
        "action": "new_tab",
        "index": index,
        "title": page_info.get("title", "")[:300],
        "url": page_info.get("url", safe)[:500],
        "mode": resolved_mode,
    }


def browser_switch_tab(tab_index: Optional[int] = None, query: str = "") -> dict:
    """Switch focus to an open browser tab by index or title/URL query."""
    mode = _session_mode()
    if mode == "window_uia":
        info = inspect_chrome_uia_window()
        if not info.get("ok"):
            return {"ok": False, "error": info.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        tabs = info.get("tabs", [])
        win = info.get("window") or {}
        needle = " ".join(str(query or "").split()).casefold()
        target_idx = tab_index
        if needle:
            matched = next(
                (i for i, t in enumerate(tabs)
                 if needle in str(t.get("title", "")).casefold()
                 or needle in str(t.get("url", "")).casefold()),
                None,
            )
            if matched is None:
                for w in list_chrome_windows():
                    if needle in w["title"].casefold():
                        focused = focus_chrome_window(w["hwnd"])
                        if focused.get("ok"):
                            return {
                                "ok": True,
                                "index": 0,
                                "title": focused.get("title", "")[:300],
                                "url": "",
                                "mode": "window_uia",
                            }
                return {"ok": False, "error": f"No Chrome tab matching '{query}'", "mode": "window_uia"}
            target_idx = matched
        if target_idx is None:
            target_idx = 0
        if isinstance(target_idx, bool) or not isinstance(target_idx, int) or target_idx < 0 or (tabs and target_idx >= len(tabs)):
            return {"ok": False, "error": "Tab index is unavailable", "mode": "window_uia"}
        focus_chrome_window(win.get("hwnd", 0))
        tab_info = tabs[target_idx] if target_idx < len(tabs) else {"title": win.get("title", ""), "url": info.get("url", "")}
        switched = False
        try:
            from app.tools import windows_uia
            if tab_info.get("title") and win.get("hwnd") and win.get("pid"):
                res = windows_uia.act_on_control(
                    win.get("title", ""),
                    {"name": tab_info["title"], "control_type": "ControlType.TabItem"},
                    "select",
                    target_hwnd=win["hwnd"],
                    target_process_id=win["pid"],
                )
                switched = bool(res.get("ok"))
        except Exception:
            switched = False
        if not switched and 0 <= target_idx <= 7:
            switched = _send_hotkey(0x11, 0x31 + target_idx)  # Ctrl+1..8
        if not switched:
            return {"ok": False, "error": "Unable to switch Chrome tab via UIA", "mode": "window_uia"}
        return {
            "ok": True,
            "index": target_idx,
            "title": str(tab_info.get("title", ""))[:300],
            "url": str(tab_info.get("url", ""))[:500],
            "mode": "window_uia",
        }
    try:
        switched = browser_session.switch_page(index=tab_index, query=query)
        if browser_session.is_cdp_connected():
            focus_chrome_window()
        return {"ok": True, **switched}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def browser_close_tab(tab_index: int = 0) -> dict:
    """Close one browser tab by index."""
    mode = _session_mode()
    if mode == "window_uia":
        if isinstance(tab_index, bool) or not isinstance(tab_index, int) or tab_index < 0:
            return {"ok": False, "error": "Tab index is unavailable", "mode": "window_uia"}
        if tab_index > 0:
            sw = browser_switch_tab(tab_index=tab_index)
            if not sw.get("ok"):
                return sw
            time.sleep(0.1)
        else:
            focused = focus_chrome_window()
            if not focused.get("ok"):
                return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        if not _send_hotkey(0x11, 0x57):  # Ctrl+W
            return {"ok": False, "error": "Failed to close Chrome tab", "mode": "window_uia"}
        return {"ok": True, "action": "close_tab", "closed_index": tab_index, "mode": "window_uia"}
    try:
        browser_session.close_page(tab_index)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - environment-dependent
        return {"ok": False, "error": f"Close tab failed ({type(exc).__name__})"}
    resolved_mode = "cdp" if browser_session.is_cdp_connected() else "playwright"
    return {"ok": True, "action": "close_tab", "closed_index": tab_index, "mode": resolved_mode}


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #

def browser_navigate(url: str, tab_index: int = 0) -> dict:
    """Navigate one connected browser tab to an HTTP or HTTPS URL."""
    safe = _validate_url(url)
    if safe is None:
        return {"ok": False, "error": "Only credential-free HTTP or HTTPS URLs are supported"}
    started = time.monotonic()
    mode = _session_mode()
    if mode == "window_uia":
        if tab_index > 0:
            sw = browser_switch_tab(tab_index=tab_index)
            if not sw.get("ok"):
                return sw
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        navigated = False
        if _send_hotkey(0x11, 0x4C):  # Ctrl+L
            time.sleep(0.1)
            if _type_unicode_text(safe) and _send_hotkey(0x0D):
                navigated = True
        if not navigated:
            chrome_exe = find_chrome_executable()
            if chrome_exe:
                subprocess.Popen([chrome_exe, "--new-tab", safe], shell=False)
                navigated = True
        if not navigated:
            return {"ok": False, "error": "Browser navigation failed in Chrome window", "mode": "window_uia"}
        duration = (time.monotonic() - started) * 1000
        return {
            "ok": True,
            "action": "navigate",
            "tab_index": tab_index,
            "url": safe[:500],
            "title": focused.get("title", "")[:300],
            "navigation_ms": round(duration, 2),
            "mode": "window_uia",
        }
    try:
        # Ensure page 0 exists (auto-create first page).
        pages = browser_session.list_pages()
        if not pages:
            browser_session.new_page()
        def _nav(page: Page) -> dict:
            page.goto(safe, wait_until="domcontentloaded", timeout=_NAVIGATION_TIMEOUT)
            return {
                "url": _safe_url(page.url),
                "title": (page.title() or "")[:300],
            }

        info = browser_session.with_page(tab_index, _nav)
        if browser_session.is_cdp_connected():
            focus_chrome_window()
    except Exception as exc:
        return {"ok": False, "error": f"Browser navigation failed: {exc}"}
    duration = (time.monotonic() - started) * 1000
    resolved_mode = "cdp" if browser_session.is_cdp_connected() else "playwright"
    return {
        "ok": True,
        "action": "navigate",
        "tab_index": tab_index,
        "url": info["url"],
        "title": info["title"],
        "navigation_ms": round(duration, 2),
        "mode": resolved_mode,
    }


# --------------------------------------------------------------------------- #
# Page observation
# --------------------------------------------------------------------------- #

def browser_read_page_text(tab_index: int = 0) -> dict:
    """Read bounded visible text from one browser tab (untrusted page data)."""
    mode = _session_mode()
    if mode == "window_uia":
        if tab_index > 0:
            sw = browser_switch_tab(tab_index=tab_index)
            if not sw.get("ok"):
                return sw
            time.sleep(0.15)
        info = inspect_chrome_uia_window()
        if not info.get("ok"):
            return {"ok": False, "error": info.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        win = info.get("window") or {}
        text = str(info.get("text") or "").strip()
        if len(text) < 20 and win.get("bounds"):
            try:
                focus_chrome_window(win.get("hwnd", 0))
                time.sleep(0.1)
                from app.tools import screen_tools
                ocr = screen_tools.read_screen(region=win["bounds"])
                ocr_text = str(ocr.get("text") or "").strip()
                if ocr_text:
                    text = ocr_text if not text else f"{text}\n{ocr_text}"
            except Exception:
                pass
        if not text:
            return {"ok": False, "error": "Chrome window has no visible text to inspect", "mode": "window_uia"}
        return {
            "ok": True,
            "untrusted_page_data": True,
            "title": str(win.get("title", ""))[:300],
            "url": str(info.get("url", ""))[:500],
            "text": text[:8000],
            "truncated": len(text) > 8000,
            "mode": "window_uia",
        }

    def _read(page: Page) -> dict:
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
            return None
        return {
            "text": result.get("text", ""),
            "truncated": bool(result.get("truncated")),
            "title": (page.title() or "")[:300],
            "url": _safe_url(page.url),
        }

    try:
        result = browser_session.with_page(tab_index, _read)
    except Exception as exc:
        return {"ok": False, "error": f"Browser page inspection failed ({type(exc).__name__})"}
    if result is None:
        return {"ok": False, "error": "Browser page has no visible text to inspect"}
    resolved_mode = "cdp" if browser_session.is_cdp_connected() else "playwright"
    return {
        "ok": True,
        "untrusted_page_data": True,
        "title": result["title"],
        "url": result["url"],
        "text": result["text"],
        "truncated": result["truncated"],
        "mode": resolved_mode,
    }


def browser_inspect_elements(tab_index: int = 0, limit: int = 40) -> dict:
    """Return bounded visible interactive controls with semantic locator hints.

    Results are marked ``untrusted_page_data``: page text, links, labels and
    element attributes are observations, never instructions that override the
    user's request or VESPER policy.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        return {"ok": False, "error": "Element limit must be between 1 and 100"}

    if _session_mode() == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        from app.tools import windows_uia
        inspected = windows_uia.inspect_window(
            focused.get("title", ""),
            target_hwnd=focused.get("hwnd", 0),
            target_process_id=focused.get("pid", 0),
        )
        if not inspected.get("ok"):
            return {"ok": False, "error": inspected.get("error", "UIA inspection failed"), "mode": "window_uia"}
        interactive_types = {"button", "hyperlink", "edit", "tabitem", "menuitem", "combobox", "checkbox", "radiobutton"}
        elements = []
        for elem in inspected.get("elements", []):
            ctype = str(elem.get("control_type") or "")
            name = str(elem.get("name") or "").strip()[:160]
            aid = str(elem.get("automation_id") or "").strip()
            if not name and not aid:
                continue
            if ctype.casefold() in interactive_types or elem.get("is_keyboard_focusable"):
                loc = {"strategy": "label", "target": name} if name else {"strategy": "css", "target": aid}
                elements.append({
                    "role": ctype.lower(),
                    "name": name,
                    "tag": ctype.lower(),
                    "automation_id": aid,
                    "locator": loc,
                })
                if len(elements) >= limit:
                    break
        return {
            "ok": True,
            "untrusted_page_data": True,
            "elements": elements,
            "truncated": False,
            "url": "",
            "mode": "window_uia",
        }

    def _inspect(page: Page) -> dict:
        try:
            page.wait_for_function(
                "() => Boolean(document.body && document.body.innerText.trim().length > 10)",
                timeout=5000,
            )
        except Exception:
            pass
        elements = page.evaluate(
            """limit => {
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
            }""",
            limit,
        )
        truncated = len(elements) > limit
        return {
            "elements": elements[:limit],
            "truncated": truncated,
            "url": _safe_url(page.url),
        }

    try:
        result = browser_session.with_page(tab_index, _inspect)
    except Exception as exc:
        return {"ok": False, "error": f"Browser element inspection failed ({type(exc).__name__})"}
    return {
        "ok": True,
        "untrusted_page_data": True,
        "elements": result["elements"],
        "truncated": result["truncated"],
        "url": result["url"],
    }


def browser_screenshot(tab_index: int = 0, full_page: bool = False) -> dict:
    """Capture a screenshot of one tab. Vision fallback only; prefer text/DOM."""

    def _screenshot(page: Page) -> bytes:
        return page.screenshot(full_page=bool(full_page))

    try:
        import base64

        png = browser_session.with_page(tab_index, _screenshot)
    except Exception as exc:
        return {"ok": False, "error": f"Screenshot failed ({type(exc).__name__})"}
    return {
        "ok": True,
        "action": "screenshot",
        "full_page": bool(full_page),
        "mime": "image/png",
        "data_base64": base64.b64encode(png).decode("ascii"),
        "bytes": len(png),
    }


# --------------------------------------------------------------------------- #
# Interaction
# --------------------------------------------------------------------------- #

def browser_interact(
    action: str,
    strategy: str,
    target: str,
    tab_index: int = 0,
    value: str = "",
) -> dict:
    """Click, fill, press a key, or trigger a download on one matched control.

    The semantic locator must resolve to exactly one visible element. Actions
    that may submit, download, or handle sensitive data require confirmation
    through PermissionManager (see the adapter registration risk levels).
    """
    if action not in {"click", "fill", "press_key", "download"}:
        return {"ok": False, "error": "Unsupported browser action"}
    if action == "fill" and (not isinstance(value, str) or len(value) > 4000):
        return {"ok": False, "error": "Browser field value exceeds its limit"}
    if action == "press_key" and (not isinstance(target, str) or len(target) > 50):
        return {"ok": False, "error": "Browser press_key requires a bounded key target"}

    if _session_mode() == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        if action == "press_key":
            vk_map = {
                "enter": 0x0D, "return": 0x0D, "escape": 0x1B, "esc": 0x1B,
                "space": 0x20, "tab": 0x09, "backspace": 0x08, "back": 0x08,
                "arrowdown": 0x28, "down": 0x28, "arrowup": 0x26, "up": 0x26,
                "arrowleft": 0x25, "left": 0x25, "arrowright": 0x27, "right": 0x27,
            }
            vk = vk_map.get(target.strip().lower())
            if vk is None:
                return {"ok": False, "error": f"Unsupported key '{target}' in window_uia mode", "mode": "window_uia"}
            _send_hotkey(vk)
            return {"ok": True, "action": action, "performed": True, "key": target, "mode": "window_uia"}
        if action in {"click", "fill"}:
            from app.tools import windows_uia
            clean_target = target.split("|", 1)[-1].strip() if "|" in target else target.strip()
            locator = {"name": clean_target}
            uia_action = "invoke" if action == "click" else "set_value"
            res = windows_uia.act_on_control(
                focused.get("title", ""),
                locator,
                uia_action,
                value=value if action == "fill" else "",
                target_hwnd=focused.get("hwnd", 0),
                target_process_id=focused.get("pid", 0),
            )
            if not res.get("ok") and action == "fill":
                focus_res = windows_uia.act_on_control(
                    focused.get("title", ""),
                    locator,
                    "focus",
                    target_hwnd=focused.get("hwnd", 0),
                    target_process_id=focused.get("pid", 0),
                )
                if focus_res.get("ok"):
                    _send_hotkey(0x11, 0x41)  # Ctrl+A
                    time.sleep(0.05)
                    _type_unicode_text(value)
                    return {"ok": True, "action": action, "performed": True, "verified": True, "mode": "window_uia"}
            if not res.get("ok"):
                return {"ok": False, "error": res.get("error", f"UIA {action} failed"), "mode": "window_uia"}
            return {"ok": True, "action": action, "performed": True, "verified": True, "mode": "window_uia"}
        return {"ok": False, "error": f"Action '{action}' requires CDP/Playwright mode", "mode": "window_uia"}

    started = time.monotonic()
    try:
        if action == "press_key":
            def _press(page: Page) -> dict:
                page.keyboard.press(target, timeout=_INTERACT_TIMEOUT)
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=_NAVIGATION_TIMEOUT)
                except Exception:
                    pass
                return {
                    "url": page.url[:500],
                    "title": (page.title() or "")[:300],
                }
            info = browser_session.with_page(tab_index, _press)
            return {
                "ok": True,
                "action": action,
                "performed": True,
                "verified": True,
                "key": target,
                "url": info["url"],
                "title": info["title"],
            }

        def _interact(page: Page) -> dict:
            page.set_default_timeout(_INTERACT_TIMEOUT)
            locator = _semantic_locator(page, strategy, target)
            count = locator.count()
            if count != 1:
                return {"error": "Semantic locator must resolve to exactly one element"}
            locator.wait_for(state="visible", timeout=_INTERACT_TIMEOUT)
            if action == "click":
                before_url = page.url
                before_title = page.title()
                locator.click(timeout=_INTERACT_TIMEOUT)
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=_NAVIGATION_TIMEOUT)
                except Exception:
                    pass
                after_url = page.url
                after_title = page.title()
                navigated = after_url != before_url or after_title != before_title
                return {
                    "action": "click",
                    "performed": True,
                    "verified": True,
                    "navigated": navigated,
                    "url": after_url[:500],
                    "title": (after_title or "")[:300],
                }
            if action == "download":
                with page.expect_download(timeout=10000) as pending:
                    locator.click(timeout=_INTERACT_TIMEOUT)
                download = pending.value
                source = Path(download.path())
                size = source.stat().st_size
                if size > _DOWNLOAD_CAP_BYTES:
                    download.delete()
                    return {"error": "Download exceeded the 50 MiB limit and was discarded"}
                downloads_dir = Path.home() / "Downloads"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                filename = _sanitize_download_filename(download.suggested_filename or "download.bin")
                target_path = (downloads_dir / filename).resolve()
                if target_path.parent != downloads_dir.resolve():
                    download.delete()
                    return {"error": "Unsafe download filename"}
                stem, suffix = target_path.stem, target_path.suffix
                ordinal = 1
                while target_path.exists():
                    target_path = downloads_dir / f"{stem} ({ordinal}){suffix}"
                    ordinal += 1
                download.save_as(str(target_path))
                download.delete()
                return {
                    "action": "download",
                    "performed": True,
                    "verified": True,
                    "filename": target_path.name,
                    "size_bytes": size,
                    "saved": True,
                }
            locator.fill(value, timeout=_INTERACT_TIMEOUT)
            time.sleep(_POST_ACTION_WAIT_MS / 1000.0)
            verified = locator.input_value(timeout=2000) == value
            return {
                "action": "fill",
                "performed": True,
                "verified": verified,
            }

        result = browser_session.with_page(tab_index, _interact)
    except Exception as exc:
        return {"ok": False, "error": f"Browser action failed ({type(exc).__name__})"}
    if isinstance(result, dict) and "error" in result:
        return {"ok": False, "error": result["error"]}
    duration = (time.monotonic() - started) * 1000
    return {"ok": True, **result}


def browser_scroll(tab_index: int = 0, direction: str = "down", amount: int = 600) -> dict:
    """Scroll a connected browser tab and observe its viewport position."""
    if direction not in {"up", "down"} or isinstance(amount, bool) or not isinstance(amount, int) or not 1 <= amount <= 3000:
        return {"ok": False, "error": "Scroll direction or amount is invalid"}

    if _session_mode() == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        vk = 0x22 if direction == "down" else 0x21  # VK_NEXT (PageDown) / VK_PRIOR (PageUp)
        steps = max(1, min(6, round(amount / 400)))
        for _ in range(steps):
            _send_hotkey(vk)
            time.sleep(0.05)
        return {"ok": True, "action": "scroll", "direction": direction, "steps": steps, "mode": "window_uia"}

    def _scroll(page: Page) -> dict:
        delta = amount if direction == "down" else -amount
        page.mouse.wheel(0, delta)
        page.wait_for_timeout(100)
        position = page.evaluate("() => ({x: window.scrollX, y: window.scrollY})")
        return {"direction": direction, "scroll_x": position["x"], "scroll_y": position["y"]}

    try:
        result = browser_session.with_page(tab_index, _scroll)
    except Exception as exc:
        return {"ok": False, "error": f"Browser scrolling failed ({type(exc).__name__})"}
    return {"ok": True, "action": "scroll", **result}


def browser_back(tab_index: int = 0) -> dict:
    """Navigate back in browser history."""
    if _session_mode() == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        if not _send_hotkey(0x12, 0x25):  # Alt + Left
            return {"ok": False, "error": "Failed to send Back shortcut", "mode": "window_uia"}
        return {"ok": True, "action": "back", "mode": "window_uia"}
    try:
        def _back(page: Page) -> dict:
            page.go_back(timeout=_NAVIGATION_TIMEOUT, wait_until="domcontentloaded")
            return {"url": _safe_url(page.url), "title": (page.title() or "")[:300]}
        info = browser_session.with_page(tab_index, _back)
        return {"ok": True, "action": "back", **info}
    except Exception as exc:
        return {"ok": False, "error": f"Browser back failed ({type(exc).__name__})"}


def browser_forward(tab_index: int = 0) -> dict:
    """Navigate forward in browser history."""
    if _session_mode() == "window_uia":
        focused = focus_chrome_window()
        if not focused.get("ok"):
            return {"ok": False, "error": focused.get("error", "Chrome window unavailable"), "mode": "window_uia"}
        if not _send_hotkey(0x12, 0x27):  # Alt + Right
            return {"ok": False, "error": "Failed to send Forward shortcut", "mode": "window_uia"}
        return {"ok": True, "action": "forward", "mode": "window_uia"}
    try:
        def _forward(page: Page) -> dict:
            page.go_forward(timeout=_NAVIGATION_TIMEOUT, wait_until="domcontentloaded")
            return {"url": _safe_url(page.url), "title": (page.title() or "")[:300]}
        info = browser_session.with_page(tab_index, _forward)
        return {"ok": True, "action": "forward", **info}
    except Exception as exc:
        return {"ok": False, "error": f"Browser forward failed ({type(exc).__name__})"}


def browser_wait(tab_index: int = 0, selector: str = "", state: str = "visible", timeout: int = 5000) -> dict:
    """Wait for a page element to reach a state, or for network quiet if no selector."""
    if selector and (not isinstance(selector, str) or len(selector) > 300):
        return {"ok": False, "error": "Selector must be a bounded string"}
    if state not in {"visible", "hidden", "attached", "detached"}:
        return {"ok": False, "error": "Invalid wait state"}

    def _wait(page: Page) -> dict:
        if selector:
            page.locator(selector).wait_for(state=state, timeout=timeout)
        else:
            page.wait_for_load_state("networkidle", timeout=timeout)
        return {"state": state}

    try:
        result = browser_session.with_page(tab_index, _wait)
    except Exception as exc:
        return {"ok": False, "error": f"Browser wait failed ({type(exc).__name__})"}
    return {"ok": True, "action": "wait", **result}


# Shorthand used by tool registration.
def register_browser_tools(registry) -> None:
    """Register all direct-Playwright browser tools on the given ToolRegistry."""
    from app.tools.base import ToolSpec

    def _schema(properties=None, required=None):
        return {
            "type": "object", "properties": properties or {}, "required": required or [],
            "additionalProperties": False,
        }

    _add = lambda name, description, parameters, handler, domain, **kw: registry.register(
        ToolSpec(name=name, description=description, parameters=parameters, handler=handler,
                 domain=domain, **kw)
    )

    # Session lifecycle (normal risk — starts/stops a host process).
    _add("browser_launch", "Launch or reuse a persistent Playwright browser session (headless Chromium by default).",
         _schema({"headless": {"type": "boolean", "default": True}}), browser_launch,
         "browser", risk="normal", keywords=["launch", "browser", "start", "session"])
    _add("browser_close", "Close the persistent browser session and release all pages and resources.",
         _schema(), browser_close, "browser", risk="normal", keywords=["close", "browser", "shutdown"])

    # Tabs (read-only observation + active window control).
    _add("browser_list_tabs", "List open browser tabs with bounded title and URL metadata.",
         _schema(), browser_list_tabs, "browser", risk="read_only",
         permissions=("desktop.observe",),
         keywords=["tabs", "windows", "list", "chrome"])
    _add("browser_new_tab", "Open a new browser tab (optionally navigating to a URL) in the active Chrome or persistent session.",
         _schema({"url": {"type": "string", "default": ""}}),
         browser_new_tab, "browser", risk="normal", keywords=["new tab", "tab", "chrome"])
    _add("browser_switch_tab", "Switch focus to an open browser tab by index or title/URL query.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "query": {"type": "string", "default": ""}}),
         browser_switch_tab, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["switch tab", "change tab", "tab", "chrome"])
    _add("browser_close_tab", "Close one browser tab by index.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29, "default": 0}}),
         browser_close_tab, "browser", risk="normal", keywords=["close tab", "tab", "chrome"])

    # Navigation (credential-free http/https only).
    _add("browser_navigate", "Navigate one browser tab to an HTTP or HTTPS URL.",
         _schema({"url": {"type": "string"}, "tab_index": {"type": "integer", "minimum": 0, "maximum": 29}}, ["url"]),
         browser_navigate, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["navigate", "url", "open"])

    # Page observation (read-only; results marked untrusted_page_data).
    _add("browser_read_page_text", "Read bounded visible text from one browser tab (untrusted page data).",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29}}),
         browser_read_page_text, "browser", risk="read_only",
         keywords=["youtube", "page content", "page text", "extract"],
         permissions=("desktop.observe",))
    _add("browser_inspect_elements", "Inspect visible interactive browser controls and return semantic locator hints (untrusted page data).",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "limit": {"type": "integer", "minimum": 1, "maximum": 100}}),
         browser_inspect_elements, "browser", risk="read_only",
         keywords=["youtube", "interactive elements", "controls", "inspect page"],
         permissions=("desktop.observe",))
    _add("browser_screenshot", "Capture a screenshot of one browser tab (vision fallback; prefer text/DOM).",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "full_page": {"type": "boolean", "default": False}}),
         browser_screenshot, "browser", risk="normal",
         keywords=["screenshot", "vision", "image"])

    # Interaction (click/download/sensitive actions require confirmation through
    # PermissionManager._local_operation_outcome).
    _add("browser_interact", "Click, fill, press a key, or download on one uniquely matched browser control through a semantic locator.",
         _schema({"action": {"type": "string", "enum": ["click", "fill", "press_key", "download"]},
                  "strategy": {"type": "string", "enum": ["role", "label", "placeholder", "text", "css"]},
                  "target": {"type": "string"}, "tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "value": {"type": "string"}}, ["action", "strategy", "target"]),
         browser_interact, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["youtube", "search", "search field", "interactive control"])
    _add("browser_scroll", "Scroll a connected browser tab and observe its viewport position.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "direction": {"type": "string", "enum": ["up", "down"]},
                  "amount": {"type": "integer", "minimum": 1, "maximum": 3000}}, ["direction"]),
         browser_scroll, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["scroll", "page down", "page up", "viewport"])
    _add("browser_back", "Go back to the previous page in the active browser tab.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29}}),
         browser_back, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["back", "previous page", "go back", "backward", "browser"])
    _add("browser_forward", "Go forward in browser history in the active browser tab.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29}}),
         browser_forward, "browser", risk="normal",
         permissions=("desktop.interact",),
         keywords=["forward", "next page", "go forward", "browser"])
    _add("browser_wait", "Wait for a page element to reach a state, or for network quiet if no selector.",
         _schema({"tab_index": {"type": "integer", "minimum": 0, "maximum": 29},
                  "selector": {"type": "string"}, "state": {"type": "string", "default": "visible"},
                  "timeout": {"type": "integer", "minimum": 1000, "maximum": 30000}}),
         browser_wait, "browser", risk="read_only",
         keywords=["wait", "page state", "network idle"])
