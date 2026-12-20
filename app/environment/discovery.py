"""Bounded, read-only inventory of the current host environment."""

from __future__ import annotations

import ipaddress
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from app.tools.app_discovery import application_registry
from app.tools.system_tools import get_active_window_title

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE: list[dict] | None = None

_SHARED_SLOW_LOCK = threading.RLock()
_SHARED_SLOW_STATE = {
    "sections": {},
    "status": {},
    "refreshed": 0.0,
    "cwd": None,
    "warming": False,
}


@dataclass
class EnvironmentSnapshot:
    collected_at: str
    sections: dict = field(default_factory=dict)
    source_status: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"collected_at": self.collected_at,
                "sections": self.sections, "source_status": self.source_status}


def _probe_gpus() -> list[dict]:
    global _GPU_CACHE
    nvidia_smi = shutil.which("nvidia-smi")
    gpus: list[dict] = []
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=3, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                gpus = [
                    {"name": row.split(",", 1)[0].strip(),
                     "memory": row.split(",", 1)[1].strip() if "," in row else None}
                    for row in result.stdout.splitlines()[:4] if row.strip()
                ]
        except Exception:
            pass
    with _GPU_CACHE_LOCK:
        _GPU_CACHE = gpus
    return list(gpus)


def _system() -> dict:
    with _GPU_CACHE_LOCK:
        cached_gpus = list(_GPU_CACHE) if _GPU_CACHE is not None else []
    if os.name == "nt":
        win_ver = sys.getwindowsversion()
        os_name = "Windows"
        os_release = "11" if win_ver.major >= 10 and win_ver.build >= 22000 else str(win_ver.major)
        os_version = f"{win_ver.major}.{win_ver.minor}.{win_ver.build}"
        arch = os.environ.get("PROCESSOR_ARCHITECTURE") or platform.machine()
        cpu_model = os.environ.get("PROCESSOR_IDENTIFIER") or None
    else:
        os_name = platform.system()
        os_release = platform.release()
        os_version = platform.version()
        arch = platform.machine()
        cpu_model = platform.processor() or None
    data = {"os": os_name, "release": os_release,
            "version": os_version, "architecture": arch,
            "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "cpu_model": cpu_model, "gpus": cached_gpus}
    try:
        import psutil
        vm = psutil.virtual_memory()
        data.update({"ram_total_gb": round(vm.total / 1024**3, 2),
                     "ram_available_gb": round(vm.available / 1024**3, 2),
                     "ram_percent": vm.percent,
                     "cpu_percent": psutil.cpu_percent(interval=None)})
        disks = []
        for item in psutil.disk_partitions(all=False)[:8]:
            mount = getattr(item, "mountpoint", None) or getattr(item, "mount", "")
            if not mount:
                continue
            try:
                usage = psutil.disk_usage(mount)
                disks.append({
                    "mount": mount,
                    "total_gb": round(usage.total / 1024**3, 1),
                    "free_gb": round(usage.free / 1024**3, 1),
                })
            except OSError:
                continue
        data["disks"] = disks
    except Exception:
        pass
    return data


def _loopback_cdp_endpoint() -> str:
    raw = os.environ.get("VESPER_CDP_ENDPOINT", "").strip() or "http://127.0.0.1:9222"
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        if parts.scheme == "http" and local and parts.port and not parts.username and not parts.password:
            return f"{parts.scheme}://{parts.netloc}"
    except (ValueError, TypeError):
        pass
    return ""


def _chrome() -> dict:
    chrome_running = False
    try:
        import psutil
        for proc in psutil.process_iter(["name"]):
            try:
                if str(proc.info.get("name") or "").casefold() == "chrome.exe":
                    chrome_running = True
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        pass

    chrome_titles: list[str] = []
    active_title = ""
    foreground_title = get_active_window_title()
    if foreground_title and "chrome" in foreground_title.casefold():
        active_title = foreground_title[:300]
    if os.name == "nt":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            def visit(hwnd, _):
                if user32.IsWindowVisible(hwnd):
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length:
                        buf = ctypes.create_unicode_buffer(min(length + 1, 512))
                        user32.GetWindowTextW(hwnd, buf, len(buf))
                        title = buf.value
                        if title and "google chrome" in title.casefold():
                            chrome_titles.append(title[:300])
                return len(chrome_titles) < 10
            user32.EnumWindows(callback_type(visit), 0)
        except Exception:
            pass

    tabs: list[dict] = []
    if chrome_running:
        endpoint = _loopback_cdp_endpoint()
        if endpoint:
            try:
                with urllib.request.urlopen(f"{endpoint}/json/list", timeout=0.05) as resp:
                    payload = json.loads(resp.read().decode("utf-8", "replace"))
                if isinstance(payload, list):
                    for entry in payload:
                        if not isinstance(entry, dict) or entry.get("type") != "page":
                            continue
                        raw_url = str(entry.get("url") or "")
                        safe_url = ""
                        try:
                            parts = urlsplit(raw_url)
                            if parts.scheme in {"http", "https"} and parts.hostname and not parts.username and not parts.password:
                                safe_url = urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))[:500]
                        except Exception:
                            safe_url = ""
                        tabs.append({
                            "title": str(entry.get("title") or "")[:300],
                            "url": safe_url,
                        })
                        if len(tabs) >= 10:
                            break
            except Exception:
                pass

    return {
        "running": bool(chrome_running or chrome_titles),
        "cdp_connected": bool(tabs),
        "active_title": active_title or (chrome_titles[0] if chrome_titles else ""),
        "window_titles": chrome_titles[:10],
        "tabs": tabs,
    }


def _processes(limit: int = 40) -> list[dict]:
    try:
        import psutil
        result = []
        for proc in psutil.process_iter([
            "pid", "name", "ppid", "exe", "cpu_percent", "memory_percent",
        ]):
            try:
                result.append(dict(proc.info))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        result.sort(key=lambda row: row.get("memory_percent") or 0, reverse=True)
        return result[:limit]
    except Exception:
        return []


def _windows() -> list[dict]:
    if os.name != "nt":
        return []
    try:
        import ctypes
        user32 = ctypes.windll.user32
        rows = []
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def visit(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length:
                    title = ctypes.create_unicode_buffer(min(length + 1, 1024))
                    user32.GetWindowTextW(hwnd, title, len(title))
                    if title.value:
                        rows.append({"title": title.value[:500], "foreground": title.value == get_active_window_title()})
            return len(rows) < 60
        user32.EnumWindows(callback_type(visit), 0)
        return rows
    except Exception:
        return []


def _runtimes() -> dict:
    names = ("python", "python3", "node", "npm", "java", "dotnet", "git", "ollama", "code")
    return {name: shutil.which(name) for name in names if shutil.which(name)}


def _development_workspace() -> dict:
    root = Path.cwd()
    excluded = {".git", ".venv", "venv", "node_modules", "__pycache__", ".idea"}
    try:
        names = sorted(item.name for item in root.iterdir() if item.name not in excluded)[:80]
    except OSError:
        names = []
    return {"path": str(root), "entries": names}


def _applications() -> dict:
    index = application_registry.index()
    packages, package_status = [], "unavailable"
    if os.name == "nt":
        try:
            command = (
                "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"
            )
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=8, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if completed.returncode == 0:
                decoded = __import__("json").loads(completed.stdout or "[]")
                if isinstance(decoded, dict):
                    decoded = [decoded]
                packages = [
                    {"name": row["Name"], "app_id": row["AppID"]}
                    for row in decoded if isinstance(row, dict)
                    and isinstance(row.get("Name"), str)
                    and isinstance(row.get("AppID"), str)
                ][:300]
                package_status = "available"
            else:
                package_status = "failed:PowerShellError"
        except Exception as exc:
            package_status = "failed:" + type(exc).__name__
    return {"applications": [
        {"name": item.name, "executable": item.executable, "source": item.source}
        for item in index.entries[:300]
    ], "packaged_applications": packages,
        "sources": {**index.source_status, "start_apps": package_status}}


class EnvironmentInventory:
    """TTL-cached inventory; collectors are injectable for deterministic tests."""

    def __init__(self, ttl_seconds: float = 10.0, collectors: dict | None = None,
                 *, slow_ttl_seconds: float = 300.0):
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.slow_ttl_seconds = max(0.0, float(slow_ttl_seconds))
        self._custom_collectors = collectors is not None
        if collectors is not None:
            self.collectors = collectors
            self._fast_collectors = collectors
            self._slow_collectors = {}
        else:
            self._fast_collectors = {
                "system": _system, "processes": _processes,
                "windows": _windows, "chrome": _chrome,
            }
            self._slow_collectors = {
                "runtimes": _runtimes,
                "workspace": _development_workspace,
                "applications": _applications,
            }
            self.collectors = {**self._fast_collectors, **self._slow_collectors}
        self._snapshot = None
        self._refreshed = 0.0
        self._snapshot_slow_ts = 0.0
        self._lock = threading.RLock()
        self._last_changes = {}

    def _warm_slow_worker(self) -> None:
        cwd = str(Path.cwd())
        sections: dict = {}
        status: dict = {}
        try:
            _probe_gpus()
        except Exception:
            pass
        for name, collect in self._slow_collectors.items():
            try:
                sections[name] = collect()
                status[name] = "available"
            except Exception as exc:
                sections[name] = {}
                status[name] = "failed:" + type(exc).__name__
        with _SHARED_SLOW_LOCK:
            _SHARED_SLOW_STATE["sections"] = sections
            _SHARED_SLOW_STATE["status"] = status
            _SHARED_SLOW_STATE["refreshed"] = time.monotonic()
            _SHARED_SLOW_STATE["cwd"] = cwd
            _SHARED_SLOW_STATE["warming"] = False

    def warm_async(self, force: bool = False) -> None:
        if self._custom_collectors:
            return
        cwd = str(Path.cwd())
        with _SHARED_SLOW_LOCK:
            if _SHARED_SLOW_STATE["warming"]:
                return
            fresh = (
                not force
                and _SHARED_SLOW_STATE["refreshed"] > 0.0
                and _SHARED_SLOW_STATE["cwd"] == cwd
                and (time.monotonic() - _SHARED_SLOW_STATE["refreshed"]) < self.slow_ttl_seconds
            )
            if fresh:
                return
            _SHARED_SLOW_STATE["warming"] = True
        thread = threading.Thread(
            target=self._warm_slow_worker,
            name="vesper-env-warm",
            daemon=True,
        )
        thread.start()

    def refresh(self, include_slow: bool = False) -> EnvironmentSnapshot:
        if self._custom_collectors:
            with self._lock:
                sections, status = {}, {}
                for name, collect in self.collectors.items():
                    try:
                        sections[name] = collect()
                        status[name] = "available"
                    except Exception as exc:
                        status[name] = "failed:" + type(exc).__name__
                current = EnvironmentSnapshot(datetime.now(timezone.utc).isoformat(), sections, status)
                previous = self._snapshot.sections if self._snapshot else {}
                self._last_changes = {name: sections.get(name) != previous.get(name)
                                      for name in set(sections) | set(previous)}
                self._snapshot = current
                self._refreshed = time.monotonic()
                return current

        if include_slow:
            self._warm_slow_worker()

        fast_sections, fast_status = {}, {}
        for name, collect in self._fast_collectors.items():
            try:
                fast_sections[name] = collect()
                fast_status[name] = "available"
            except Exception as exc:
                fast_status[name] = "failed:" + type(exc).__name__

        cwd = str(Path.cwd())
        with _SHARED_SLOW_LOCK:
            slow_ready = (
                _SHARED_SLOW_STATE["refreshed"] > 0.0
                and _SHARED_SLOW_STATE["cwd"] == cwd
                and (time.monotonic() - _SHARED_SLOW_STATE["refreshed"]) < self.slow_ttl_seconds
            )
            slow_sections = dict(_SHARED_SLOW_STATE["sections"]) if slow_ready else {}
            slow_status = dict(_SHARED_SLOW_STATE["status"]) if slow_ready else {}
            slow_ts = _SHARED_SLOW_STATE["refreshed"] if slow_ready else 0.0

        if not slow_ready:
            self.warm_async()

        sections = dict(fast_sections)
        status = dict(fast_status)
        for name in self._slow_collectors:
            if name in slow_sections:
                sections[name] = slow_sections[name]
                status[name] = slow_status.get(name, "available")
            else:
                sections[name] = {}
                status[name] = "warming"

        with self._lock:
            current = EnvironmentSnapshot(datetime.now(timezone.utc).isoformat(), sections, status)
            previous = self._snapshot.sections if self._snapshot else {}
            self._last_changes = {name: sections.get(name) != previous.get(name)
                                  for name in set(sections) | set(previous)}
            self._snapshot = current
            self._refreshed = time.monotonic()
            self._snapshot_slow_ts = slow_ts
            return current

    def snapshot(self, refresh: bool = False) -> EnvironmentSnapshot:
        if self._custom_collectors:
            with self._lock:
                stale = self._snapshot is None or time.monotonic() - self._refreshed >= self.ttl_seconds
                return self.refresh() if refresh or stale else self._snapshot

        with self._lock:
            stale = self._snapshot is None or time.monotonic() - self._refreshed >= self.ttl_seconds
            if refresh:
                self.warm_async(force=True)
                return self.refresh(include_slow=False)
            if stale:
                return self.refresh(include_slow=False)
            with _SHARED_SLOW_LOCK:
                if _SHARED_SLOW_STATE["refreshed"] > self._snapshot_slow_ts and _SHARED_SLOW_STATE["cwd"] == str(Path.cwd()):
                    merged_sections = dict(self._snapshot.sections)
                    merged_status = dict(self._snapshot.source_status)
                    merged_sections.update(_SHARED_SLOW_STATE["sections"])
                    merged_status.update(_SHARED_SLOW_STATE["status"])
                    self._snapshot = EnvironmentSnapshot(
                        self._snapshot.collected_at,
                        merged_sections,
                        merged_status,
                    )
                    self._snapshot_slow_ts = _SHARED_SLOW_STATE["refreshed"]
            return self._snapshot

    @property
    def last_changes(self) -> dict:
        return dict(self._last_changes)
