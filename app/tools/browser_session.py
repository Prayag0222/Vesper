"""Persistent Playwright browser session manager.

Holds one long-lived browser + browser context so browser tool calls reuse
an established session instead of reconnecting each time. Supports direct
Chromium launch (default, no CDP endpoint required) and host-configured
CDP endpoint connection as a fallback.

Playwright's Sync API cannot run inside an asyncio event loop (e.g. under
pytest's anyio plugin). All Playwright operations therefore run on a
dedicated worker thread that owns its own event loop, keeping the caller's
loop free.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import ipaddress
import json
import os
import shutil
import socket
import threading
import time
import urllib.request
from typing import Callable, Optional
from urllib.parse import urlsplit, urlunsplit

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

_MAX_PAGES = 30
_NAVIGATION_TIMEOUT = 8000
_DEFAULT_IDLE_MINUTES = 30
_DEFAULT_CDP_ENDPOINT = "http://127.0.0.1:9222"


def _validate_loopback_cdp_url(endpoint: str) -> str:
    raw = str(endpoint or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
        local = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
        if (
            parts.scheme != "http"
            or not local
            or not parts.port
            or parts.username
            or parts.password
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            return ""
        return f"{parts.scheme}://{parts.netloc}"
    except (ValueError, TypeError):
        return ""


def probe_cdp_endpoint(endpoint: str, timeout: float = 0.2) -> bool:
    """Return True if a loopback CDP HTTP endpoint responds on /json/version."""
    validated = _validate_loopback_cdp_url(endpoint)
    if not validated:
        return False
    parts = urlsplit(validated)
    host = parts.hostname or "127.0.0.1"
    port = parts.port
    if not port:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=min(timeout, 0.15)):
            pass
    except OSError:
        return False
    try:
        with urllib.request.urlopen(f"{validated}/json/version", timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return False
            data = json.loads(resp.read(8192).decode("utf-8", "replace"))
            return isinstance(data, dict) and bool(
                data.get("webSocketDebuggerUrl") or data.get("Browser")
            )
    except Exception:
        return False


def _loopback_cdp_endpoint(*, allow_autodetect: bool = True) -> str:
    """Return a validated loopback CDP endpoint, or empty string.

    Uses VESPER_CDP_ENDPOINT when set; otherwise probes http://127.0.0.1:9222/json/version
    when allow_autodetect is True.
    """
    env_endpoint = os.environ.get("VESPER_CDP_ENDPOINT", "").strip()
    if env_endpoint:
        return _validate_loopback_cdp_url(env_endpoint)
    if allow_autodetect and probe_cdp_endpoint(_DEFAULT_CDP_ENDPOINT, timeout=0.2):
        return _DEFAULT_CDP_ENDPOINT
    return ""


def is_cdp_available() -> bool:
    return bool(_loopback_cdp_endpoint(allow_autodetect=True))


def find_chrome_executable() -> str:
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


def _chrome_pids() -> set[int]:
    pids: set[int] = set()
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                if str(proc.info.get("name") or "").casefold() == "chrome.exe":
                    pids.add(int(proc.info["pid"]))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        pass
    return pids


def list_chrome_windows() -> list[dict]:
    """Enumerate visible top-level Google Chrome windows on Windows."""
    if os.name != "nt":
        return []
    pids = _chrome_pids()
    windows: list[dict] = []
    try:
        user32 = ctypes.windll.user32
        get_pid = user32.GetWindowThreadProcessId
        get_pid.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.DWORD)]
        get_pid.restype = ctypes.wintypes.DWORD
        foreground_hwnd = int(user32.GetForegroundWindow() or 0)
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def visit(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                pid_val = ctypes.wintypes.DWORD()
                get_pid(hwnd, ctypes.byref(pid_val))
                length = user32.GetWindowTextLengthW(hwnd)
                title = ""
                if length:
                    buf = ctypes.create_unicode_buffer(min(length + 1, 512))
                    user32.GetWindowTextW(hwnd, buf, len(buf))
                    title = buf.value
                is_chrome_pid = pid_val.value in pids
                is_chrome_title = "google chrome" in title.casefold()
                if title and (is_chrome_pid or is_chrome_title):
                    rect = ctypes.wintypes.RECT()
                    user32.GetWindowRect(hwnd, ctypes.byref(rect))
                    windows.append({
                        "hwnd": int(hwnd),
                        "pid": int(pid_val.value),
                        "title": title[:300],
                        "minimized": bool(user32.IsIconic(hwnd)),
                        "foreground": int(hwnd) == foreground_hwnd,
                        "bounds": {
                            "left": int(rect.left),
                            "top": int(rect.top),
                            "width": max(0, int(rect.right - rect.left)),
                            "height": max(0, int(rect.bottom - rect.top)),
                        },
                    })
            return len(windows) < 20

        user32.EnumWindows(callback_type(visit), 0)
    except Exception:
        return []
    windows.sort(key=lambda w: (not w["foreground"], w["minimized"]))
    return windows


def is_chrome_running() -> bool:
    return bool(_chrome_pids() or list_chrome_windows())


def focus_chrome_window(hwnd: int = 0) -> dict:
    """Restore and bring the active (or specified) Chrome window to the foreground."""
    if os.name != "nt":
        return {"ok": False, "error": "Window focus requires Windows"}
    windows = list_chrome_windows()
    if not windows:
        return {"ok": False, "error": "No visible Chrome window found"}
    target = next((w for w in windows if hwnd and w["hwnd"] == int(hwnd)), windows[0])
    target_hwnd = int(target["hwnd"])
    try:
        user32 = ctypes.windll.user32
        if user32.IsIconic(target_hwnd):
            user32.ShowWindow(target_hwnd, 9)  # SW_RESTORE
        else:
            user32.ShowWindow(target_hwnd, 5)  # SW_SHOW
        fg = user32.GetForegroundWindow()
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
        try:
            user32.SwitchToThisWindow(target_hwnd, True)
            user32.BringWindowToTop(target_hwnd)
            user32.SetForegroundWindow(target_hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(fg_tid, cur_tid, False)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "hwnd": target_hwnd,
        "pid": target["pid"],
        "title": target["title"],
        "bounds": target.get("bounds"),
    }


def inspect_chrome_uia_window(hwnd: int = 0) -> dict:
    """Inspect a non-CDP Chrome window using Windows UI Automation."""
    windows = list_chrome_windows()
    if not windows:
        return {"ok": False, "error": "No visible Chrome window found"}
    target = next((w for w in windows if hwnd and w["hwnd"] == int(hwnd)), windows[0])
    address_url = ""
    tabs: list[dict] = []
    document_texts: list[str] = []
    try:
        from app.tools import windows_uia
        inspected = windows_uia.inspect_window(
            target["title"],
            target_hwnd=target["hwnd"],
            target_process_id=target["pid"],
        )
        if inspected.get("ok"):
            for elem in inspected.get("elements", []):
                ctype = str(elem.get("control_type") or "")
                name = str(elem.get("name") or "").strip()
                value = str(elem.get("value") or "").strip()
                aid = str(elem.get("automation_id") or "").strip()
                if not address_url and (
                    "address and search bar" in name.casefold()
                    or "omnibox" in aid.casefold()
                    or ("edit" in ctype.casefold() and ("." in value or value.startswith(("http://", "https://"))))
                ):
                    candidate = value
                    if candidate and "://" not in candidate and "." in candidate and " " not in candidate:
                        candidate = "https://" + candidate
                    address_url = candidate[:500]
                if "tabitem" in ctype.casefold() and name:
                    tabs.append({
                        "index": len(tabs),
                        "title": name[:300],
                        "url": "",
                        "active": bool(elem.get("selection_state")),
                    })
                if any(tok in ctype.casefold() for tok in ("text", "document", "hyperlink", "heading")) and name:
                    if name not in document_texts:
                        document_texts.append(name)
            for tab in tabs:
                if tab.get("active") and address_url:
                    tab["url"] = address_url
    except Exception:
        pass
    if not tabs:
        for i, win in enumerate(windows):
            title = win["title"]
            clean_title = title[:-16].strip() if title.endswith(" - Google Chrome") else title
            tabs.append({
                "index": i,
                "title": clean_title[:300],
                "url": address_url if i == 0 else "",
                "active": i == 0,
            })
    return {
        "ok": True,
        "window": target,
        "url": address_url,
        "tabs": tabs[:30],
        "text": "\n".join(document_texts)[:8000],
    }


def _safe_page_url(raw_url: str) -> str:
    try:
        parts = urlsplit(raw_url or "")
        return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))[:500]
    except Exception:
        return (raw_url or "")[:500]


class _PlaywrightThread(threading.Thread):
    """Dedicated thread that owns the Playwright sync API event loop.

    All browser operations are marshalled onto this thread so the Sync API
    is never invoked inside a caller-owned asyncio loop.
    """

    def __init__(
        self,
        headless: bool = True,
        cdp_endpoint: Optional[str] = None,
        max_pages: int = _MAX_PAGES,
        idle_minutes: int = _DEFAULT_IDLE_MINUTES,
    ) -> None:
        super().__init__(name="vesper-browser", daemon=True)
        self.headless = headless
        self._explicit_cdp_endpoint = _validate_loopback_cdp_url(cdp_endpoint) if cdp_endpoint else ""
        self.cdp_endpoint = self._explicit_cdp_endpoint
        self.max_pages = max_pages
        self.idle_minutes = idle_minutes
        self._inbox: list[tuple[Callable, object]] = []
        self._lock = threading.Condition()
        self._stop = False
        self._ready = threading.Event()
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._pages: list[Page] = []
        self._connected_via_cdp: bool = False
        self._last_activity: Optional[float] = None
        self._exception: Optional[BaseException] = None
        # Start the worker thread that owns the Playwright sync API event loop.
        threading.Thread.start(self)

    # ---- thread main loop ------------------------------------------------ #

    def run(self) -> None:
        try:
            self._playwright = sync_playwright().start()
        except BaseException as exc:
            self._exception = exc
            self._ready.set()
            return
        self._ready.set()
        while True:
            with self._lock:
                while not self._inbox and not self._stop:
                    self._lock.wait()
                if self._stop:
                    break
                item = self._inbox.pop(0)
            fn, result_holder = item
            try:
                result_holder["value"] = fn()
                result_holder["error"] = None
            except BaseException as exc:
                result_holder["error"] = exc
            with self._lock:
                result_holder["done"] = True
                self._lock.notify_all()

    # ---- marshalled calls ------------------------------------------------- #

    def _call(self, fn: Callable):
        """Run ``fn`` on the Playwright thread, raising any exception."""
        holder: dict = {"value": None, "error": None, "done": False}
        with self._lock:
            self._inbox.append((fn, holder))
            self._lock.notify_all()
        while True:
            with self._lock:
                if holder["done"]:
                    break
                self._lock.wait(timeout=300)
            if holder["done"]:
                break
        if holder["error"] is not None:
            raise holder["error"]
        return holder["value"]

    def _resolve_cdp_endpoint(self) -> str:
        if self._explicit_cdp_endpoint:
            return self._explicit_cdp_endpoint
        endpoint = _loopback_cdp_endpoint(allow_autodetect=True)
        self.cdp_endpoint = endpoint
        return endpoint

    def _sync_pages_locked(self) -> None:
        if self._context is None:
            self._pages = []
            return
        try:
            context_pages = list(self._context.pages)
        except Exception:
            return
        filtered = []
        for page in context_pages:
            try:
                is_closed = getattr(page, "is_closed", None)
                if callable(is_closed) and is_closed():
                    continue
            except Exception:
                pass
            filtered.append(page)
        if self._connected_via_cdp or filtered or not self._pages:
            self._pages = filtered[:self.max_pages]

    def _disconnect_locked(self) -> None:
        if self._connected_via_cdp:
            # Never close user tabs, context, or browser on an attached CDP Chrome session.
            self._pages = []
            self._context = None
            self._browser = None
            self._connected_via_cdp = False
            self._last_activity = None
            return
        for page in list(self._pages):
            try:
                page.close()
            except Exception:
                pass
        self._pages = []
        if self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        self._connected_via_cdp = False
        self._last_activity = None

    def _ensure_started(self) -> None:
        self._ready.wait(timeout=30)
        if self._exception is not None:
            raise self._exception
        if self._browser is not None and self._context is not None:
            if self._connected_via_cdp:
                is_connected = getattr(self._browser, "is_connected", None)
                if callable(is_connected) and not is_connected():
                    self._disconnect_locked()
                else:
                    self._sync_pages_locked()
            else:
                cdp = self._resolve_cdp_endpoint()
                if cdp:
                    self._disconnect_locked()
        if self._browser is None or self._context is None:
            self._start_locked()

    def _start_locked(self) -> None:
        cdp = self._resolve_cdp_endpoint()
        if cdp:
            self._browser = self._playwright.chromium.connect_over_cdp(cdp, timeout=5000)
            self._connected_via_cdp = True
            contexts = list(getattr(self._browser, "contexts", []) or [])
            if contexts:
                self._context = contexts[0]
            else:
                self._context = self._browser.new_context()
            self._sync_pages_locked()
        else:
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            self._connected_via_cdp = False
            self._context = self._browser.new_context()
            self._pages = []
        self._last_activity = time.monotonic()

    def start(self, headless: bool = True) -> None:
        """Start (or reuse) the persistent browser session."""
        self._call(lambda: self._do_start(headless))

    def _do_start(self, headless: bool) -> None:
        if headless is not None:
            self.headless = headless
        if self._browser is not None and self._context is not None:
            self._ensure_started()
            return
        self._start_locked()

    def stop(self) -> None:
        """Disconnect or close the persistent browser session cleanly."""

        def _do_stop() -> None:
            self._disconnect_locked()
            if self._playwright is not None:
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None

        self._call(_do_stop)
        with self._lock:
            self._stop = True
            self._lock.notify_all()
        self.join(timeout=30)

    def is_started(self) -> bool:
        return self._browser is not None and self._context is not None

    def is_cdp_connected(self) -> bool:
        return self.is_started() and self._connected_via_cdp

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    def _idle_expired(self) -> bool:
        if self._last_activity is None:
            return False
        return (time.monotonic() - self._last_activity) > self.idle_minutes * 60

    # ---- pages / tabs ------------------------------------------------------ #

    def page(self, index: int) -> Page:
        def _get() -> Page:
            self._ensure_started()
            self._sync_pages_locked()
            self._touch()
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self._pages):
                raise ValueError("Tab index is unavailable")
            return self._pages[index]

        return self._call(_get)

    def with_page(self, index: int, fn):
        """Run ``fn(page)`` on the Playwright thread and return its result.

        This is the only safe way to interact with Playwright Page objects
        across threads.
        """
        def _run():
            self._ensure_started()
            self._sync_pages_locked()
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self._pages):
                raise ValueError("Tab index is unavailable")
            page = self._pages[index]
            self._touch()
            return fn(page)

        return self._call(_run)

    def new_page(self, url: str = "") -> int:
        def _create() -> int:
            self._ensure_started()
            self._sync_pages_locked()
            self._touch()
            if len(self._pages) >= self.max_pages:
                raise ValueError(f"Maximum {self.max_pages} pages reached")
            page = self._context.new_page()
            if url:
                page.goto(url, wait_until="domcontentloaded", timeout=_NAVIGATION_TIMEOUT)
            self._sync_pages_locked()
            if page in self._pages:
                return self._pages.index(page)
            self._pages.append(page)
            return len(self._pages) - 1

        return self._call(_create)

    def close_page(self, index: int) -> None:
        def _close() -> None:
            self._ensure_started()
            self._sync_pages_locked()
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self._pages):
                raise ValueError("Tab index is unavailable")
            page = self._pages[index]
            try:
                page.close()
            except Exception:
                pass
            if 0 <= index < len(self._pages):
                self._pages.pop(index)
            self._sync_pages_locked()

        self._call(_close)

    def switch_page(self, index: Optional[int] = None, query: str = "") -> dict:
        def _switch() -> dict:
            self._ensure_started()
            self._sync_pages_locked()
            self._touch()
            if not self._pages:
                raise ValueError("No browser tabs are open")
            target_idx = index
            needle = " ".join(str(query or "").split()).casefold()
            if needle:
                matched = None
                for i, page in enumerate(self._pages):
                    try:
                        title = (page.title() or "").casefold()
                    except Exception:
                        title = ""
                    url = (page.url or "").casefold()
                    if needle in title or needle in url:
                        matched = i
                        break
                if matched is not None:
                    target_idx = matched
                elif target_idx is None:
                    raise ValueError(f"No browser tab matching '{query}'")
            if target_idx is None:
                target_idx = 0
            if isinstance(target_idx, bool) or not isinstance(target_idx, int) or not 0 <= target_idx < len(self._pages):
                raise ValueError("Tab index is unavailable")
            page = self._pages[target_idx]
            page.bring_to_front()
            try:
                title = (page.title() or "")[:300]
            except Exception:
                title = ""
            return {
                "index": target_idx,
                "title": title,
                "url": _safe_page_url(page.url or ""),
                "mode": "cdp" if self._connected_via_cdp else "playwright",
            }

        return self._call(_switch)

    def list_pages(self) -> list[dict]:
        def _list() -> list[dict]:
            self._ensure_started()
            self._sync_pages_locked()
            self._touch()
            result = []
            for i, page in enumerate(self._pages):
                try:
                    title = (page.title() or "")[:300]
                except Exception:
                    title = ""
                result.append(
                    {
                        "index": i,
                        "title": title,
                        "url": _safe_page_url(page.url or ""),
                    }
                )
            return result

        return self._call(_list)

    # ---- navigation -------------------------------------------------------- #

    def goto(self, index: int, url: str, wait_until: str = "domcontentloaded", timeout: int = _NAVIGATION_TIMEOUT) -> dict:
        def _navigate() -> dict:
            self._ensure_started()
            self._sync_pages_locked()
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self._pages):
                raise ValueError("Tab index is unavailable")
            page = self._pages[index]
            page.goto(url, wait_until=wait_until, timeout=timeout)
            self._touch()
            return {
                "url": _safe_page_url(page.url or ""),
                "title": (page.title() or "")[:300],
            }

        return self._call(_navigate)


# Module-level singleton session (headless by default).
browser_session = _PlaywrightThread()
