"""
Dynamic Windows application discovery and deterministic resolution.

Replaces hardcoded application lists with evidence-based discovery from the
live Windows environment. Applications are collected from:

1. Start Menu shortcuts (per-user and system-wide ``*.lnk``), which carry
   user-facing display names plus their executable target and arguments.
2. Registry ``App Paths`` entries (HKLM + HKCU), mapping an executable name to
   a fully qualified path.
3. Registry ``Uninstall`` entries, using ``InstallLocation`` / ``DisplayIcon``.
4. Every directory on ``PATH``, which resolves system tools such as
   ``notepad.exe`` and ``calc.exe``.

Entries are normalised into a searchable index supporting exact names, partial
names, aliases derived from the executable itself, spelling mistakes and
ambiguity detection. No specific application is hardcoded; Notepad,
Calculator, Chrome, Brave and VS Code are only acceptance-test inputs.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import shlex
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_EXECUTABLE_SUFFIXES = (".exe", ".bat", ".cmd", ".com")

# Words with no identifying value when matching names.
_NOISE_TOKENS = frozenset({
    "app", "application", "launcher", "launch", "windows", "microsoft",
    "the", "a", "an", "x64", "x86", "win32", "win64", "bin", "program",
    "shortcut", "32bit", "64bit", "v", "version",
})


def _expand(path: str) -> str:
    return os.path.expandvars(str(path or "").strip().strip('"'))


def _is_executable(candidate: str) -> bool:
    return bool(candidate) and candidate.lower().endswith(_EXECUTABLE_SUFFIXES)


def _display_name_of(path: str) -> str:
    return os.path.splitext(os.path.basename(str(path or "")))[0]


@dataclass(frozen=True)
class DiscoveredApplication:
    """A single launchable application entry."""

    name: str
    executable: str
    aliases: tuple = ()
    arguments: str = ""
    working_directory: str = ""
    source: str = "unknown"
    source_path: str = ""

    @property
    def key(self) -> str:
        executable = os.path.normcase(os.path.normpath(self.executable))
        arguments = str(self.arguments or "").strip()
        return os.path.normcase(os.path.normpath(executable)) + ("\0" + arguments if arguments else "")

    @property
    def executable_key(self) -> str:
        return os.path.normcase(os.path.normpath(self.executable))

    @property
    def process_name(self) -> str:
        """Basename used to verify the running process after launch."""
        return os.path.basename(self.executable)


def _derive_aliases(display_name: str, executable: str) -> tuple:
    """
    Derive generic aliases from the text Windows itself provides.

    Aliases come from the shortcut name, the registry display name and the
    executable stem -- never from a hardcoded list.
    """
    candidates = set()
    sources = {str(display_name or ""), _display_name_of(executable)}
    for source in sources:
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", source.lower()).strip()
        tokens = [t for t in cleaned.split() if t and t not in _NOISE_TOKENS]
        if not tokens:
            continue
        candidates.add("".join(tokens))
        candidates.add(" ".join(tokens))
        for size in range(1, len(tokens)):
            for group in (tokens[:size], tokens[-size:]):
                candidates.add(" ".join(group))
                candidates.add("".join(group))
        for token in tokens:
            candidates.add(token)
    return tuple(sorted(a for a in candidates if len(a) >= 2))


@dataclass
class ApplicationIndex:
    entries: List[DiscoveredApplication] = field(default_factory=list)
    _by_key: Dict[str, DiscoveredApplication] = field(default_factory=dict)
    source_status: Dict[str, dict] = field(default_factory=dict)

    def add(self, entry: DiscoveredApplication) -> bool:
        if not entry.executable or entry.key in self._by_key:
            return False
        self.entries.append(entry)
        self._by_key[entry.key] = entry
        return True

    def __len__(self) -> int:
        return len(self.entries)


def _read_registry_string(key, value_name: str) -> str:
    import winreg

    try:
        value, _type = winreg.QueryValueEx(key, value_name)
    except OSError:
        return ""
    return str(value) if value is not None else ""


def _first_exe_in_directory(directory: str) -> str:
    directory = _expand(directory)
    if not directory or not os.path.isdir(directory):
        return ""
    for root, _dirs, files in os.walk(directory):
        for filename in files:
            lowered = filename.lower()
            if not lowered.endswith(".exe"):
                continue
            if any(token in lowered for token in ("unins", "crash", "updater", "update")):
                continue
            return os.path.join(root, filename)
    return ""


# ---------------------------------------------------------------------------
# Discovery sources
# ---------------------------------------------------------------------------

def _discover_start_menu(index: ApplicationIndex) -> int:
    shell = None
    try:
        import win32com.client

        shell = win32com.client.Dispatch("WScript.Shell")
    except Exception:
        logger.info("WScript.Shell unavailable; Start Menu discovery skipped")

    if shell is None:
        return None

    relative = os.path.join("Microsoft", "Windows", "Start Menu", "Programs")
    roots = [
        os.path.join(_expand("%APPDATA%"), relative),
        os.path.join(_expand("%PROGRAMDATA%"), relative),
    ]
    if not any(os.path.isdir(root) for root in roots):
        return None

    discovered = 0
    for root in roots:
        if not os.path.isdir(root):
            continue
        for current, _dirs, files in os.walk(root):
            for filename in files:
                if not filename.lower().endswith(".lnk"):
                    continue
                shortcut_path = os.path.join(current, filename)
                try:
                    shortcut = shell.CreateShortcut(shortcut_path)
                    target = _expand(shortcut.TargetPath)
                    arguments = str(shortcut.Arguments or "")
                    working_directory = _expand(shortcut.WorkingDirectory)
                except Exception:
                    continue
                if not _is_executable(target) or not os.path.isfile(target):
                    continue
                display_name = os.path.splitext(filename)[0]
                entry = DiscoveredApplication(
                    name=display_name,
                    executable=target,
                    aliases=_derive_aliases(display_name, target),
                    arguments=arguments,
                    working_directory=working_directory,
                    source="start_menu",
                    source_path=shortcut_path,
                )
                if index.add(entry):
                    discovered += 1
    return discovered


def _discover_app_paths(index: ApplicationIndex) -> int:
    import winreg

    discovered = 0
    for root, subkey in (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as parent:
                for position in range(winreg.QueryInfoKey(parent)[0]):
                    try:
                        value_name = winreg.EnumKey(parent, position)
                        with winreg.OpenKey(parent, value_name) as child:
                            target = _expand(_read_registry_string(child, ""))
                    except OSError:
                        continue
                    if not _is_executable(target) or not os.path.isfile(target):
                        continue
                    display_name = _display_name_of(value_name)
                    entry = DiscoveredApplication(
                        name=display_name,
                        executable=target,
                        aliases=_derive_aliases(display_name, target),
                        source="app_paths",
                        source_path=f"{subkey}\\{value_name}",
                    )
                    if index.add(entry):
                        discovered += 1
        except OSError:
            continue
    return discovered


def _discover_uninstall(index: ApplicationIndex) -> int:
    import winreg

    discovered = 0
    for root, subkey in (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as parent:
                for position in range(winreg.QueryInfoKey(parent)[0]):
                    try:
                        value_name = winreg.EnumKey(parent, position)
                        with winreg.OpenKey(parent, value_name) as child:
                            display_name = _read_registry_string(child, "DisplayName")
                            install_location = _read_registry_string(child, "InstallLocation")
                            display_icon = _read_registry_string(child, "DisplayIcon")
                    except OSError:
                        continue
                    if not display_name:
                        continue
                    target = ""
                    if _is_executable(display_icon):
                        candidate = _expand(display_icon.split(",")[0])
                        if os.path.isfile(candidate):
                            target = candidate
                    if not target and install_location:
                        target = _first_exe_in_directory(install_location)
                    if not target or not os.path.isfile(target):
                        continue
                    entry = DiscoveredApplication(
                        name=display_name,
                        executable=target,
                        aliases=_derive_aliases(display_name, target),
                        source="uninstall",
                        source_path=f"{subkey}\\{value_name}",
                    )
                    if index.add(entry):
                        discovered += 1
        except OSError:
            continue
    return discovered


def _discover_path(index: ApplicationIndex) -> int:
    discovered = 0
    seen = set()
    for raw in os.environ.get("PATH", "").split(os.pathsep):
        directory = _expand(raw)
        if not directory or not os.path.isdir(directory):
            continue
        normalised = os.path.normcase(os.path.normpath(directory))
        if normalised in seen:
            continue
        seen.add(normalised)
        try:
            listing = os.listdir(directory)
        except (PermissionError, OSError):
            continue
        for filename in listing:
            if not _is_executable(filename):
                continue
            target = os.path.join(directory, filename)
            if not os.path.isfile(target):
                continue
            display_name = _display_name_of(filename)
            entry = DiscoveredApplication(
                name=display_name,
                executable=target,
                aliases=_derive_aliases(display_name, target),
                source="path",
                source_path=directory,
            )
            if index.add(entry):
                discovered += 1
    return discovered


def _discover_start_apps(index: ApplicationIndex) -> int:
    """Discover packaged Windows applications exposed by Get-StartApps."""
    if os.name != "nt":
        return None

    import json
    import shutil
    import subprocess

    explorer = shutil.which("explorer.exe")
    if not explorer:
        windows_dir = _expand("%WINDIR%")
        candidate = os.path.join(windows_dir, "explorer.exe")
        explorer = candidate if os.path.isfile(candidate) else ""
    if not explorer:
        return None

    command = "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None

    try:
        rows = json.loads(completed.stdout or "[]")
    except json.JSONDecodeError:
        return None
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        return None

    discovered = 0
    for row in rows[:500]:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or "").strip()[:256]
        app_id = str(row.get("AppID") or "").strip()[:512]
        if not name or not app_id or "\x00" in app_id:
            continue
        entry = DiscoveredApplication(
            name=name,
            executable=explorer,
            aliases=_derive_aliases(name, name),
            arguments=f"shell:AppsFolder\\{app_id}",
            source="packaged",
            source_path="Get-StartApps",
        )
        if index.add(entry):
            discovered += 1
    return discovered


def build_index(collectors=None) -> ApplicationIndex:
    """Collect applications from every supported Windows source."""
    started = time.perf_counter()
    index = ApplicationIndex()
    collectors = collectors or {
        "start_menu": _discover_start_menu,
        "app_paths": _discover_app_paths,
        "uninstall": _discover_uninstall,
        "path": _discover_path,
        "packaged": _discover_start_apps,
    }
    for source, collector in collectors.items():
        try:
            count = collector(index)
            status = "complete" if count is not None else "unavailable"
            index.source_status[source] = {"status": status, "entries_added": count or 0}
            logger.info("Application source %s: %s (%d entries)", source, status, count or 0)
        except Exception as exc:
            index.source_status[source] = {
                "status": "failed", "entries_added": 0, "error_type": type(exc).__name__,
            }
            logger.exception("Application source %s failed", source)
    logger.info(
        "Application index built with %d entries in %.2fs",
        len(index), time.perf_counter() - started,
    )
    return index


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Match:
    application: DiscoveredApplication
    score: float
    strategy: str


@dataclass(frozen=True)
class Resolution:
    status: str                                   # resolved | ambiguous | not_found
    application: Optional[DiscoveredApplication] = None
    matches: tuple = ()
    reason: str = ""


def _token_set(name: str) -> frozenset:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", str(name or "").lower())
    return frozenset(t for t in cleaned.split() if t and t not in _NOISE_TOKENS)


def _score(query: str, entry: DiscoveredApplication) -> Match:
    """Deterministically score a query against a single index entry."""
    if not query:
        return Match(entry, 0.0, "empty")

    names = [entry.name.lower(), _display_name_of(entry.executable).lower()]
    names.extend(alias.lower() for alias in entry.aliases)
    names = [n for n in dict.fromkeys(names) if n]

    if query in names:
        return Match(entry, 1.0, "exact")

    query_tokens = _token_set(query)
    best = Match(entry, 0.0, "none")

    for name in names:
        name_tokens = _token_set(name)

        # Contiguous containment: "code" inside "vs code", "note" inside "notepad".
        if query in name or name in query:
            ratio = min(len(query), len(name)) / max(len(query), len(name))
            score = 0.85 + 0.1 * ratio
            if score > best.score:
                best = Match(entry, min(score, 0.99), "substring")

        # Token containment: every query token appears in the name.
        if query_tokens and name_tokens:
            overlap = len(query_tokens & name_tokens)
            if overlap == len(query_tokens):
                score = 0.9 - min(0.05 * (len(name_tokens) - overlap), 0.15)
                if score > best.score:
                    best = Match(entry, score, "token_containment")

        # Prefix: "calcul" -> "calculator", "vis" -> "visual studio code".
        common = os.path.commonprefix([query, name])
        if len(common) >= 4:
            coverage = len(common) / max(len(query), len(name))
            if coverage >= 0.6:
                score = 0.75 + 0.15 * coverage
                if score > best.score:
                    best = Match(entry, min(score, 0.94), "prefix")

        # Typo tolerance: "note pad" -> "notepad", "clac" -> "calc".
        similarity = SequenceMatcher(None, query, name).ratio()
        if similarity >= 0.75 and similarity > best.score:
            best = Match(entry, similarity, "fuzzy")

    return best


def resolve(query: str, index: ApplicationIndex) -> Resolution:
    """Resolve a query to one application, or explain why that is impossible."""
    cleaned = str(query or "").strip().lower()
    if not cleaned:
        return Resolution("not_found", reason="No application name was provided")

    # A fully qualified executable path is a stronger identifier than an
    # alias or fuzzy display-name match, which may be ambiguous (for example,
    # multiple PATH shims named notepad.exe).
    normalized_path = os.path.normcase(os.path.normpath(os.path.expandvars(str(query).strip().strip('"'))))
    exact_paths = [entry for entry in index.entries if entry.executable_key == normalized_path]
    exact_path_unique = {entry.executable_key: entry for entry in exact_paths}
    if len(exact_path_unique) == 1:
        entry = next(iter(exact_path_unique.values()))
        return Resolution("resolved", application=entry,
                          matches=(Match(entry, 1.0, "exact_executable_path"),),
                          reason="exact_executable_path")
    if len(exact_paths) > 1:
        return Resolution("ambiguous", matches=tuple(Match(entry, 1.0, "exact_executable_path")
                                                       for entry in exact_paths),
                          reason="Executable path appears more than once in the application inventory")

    # Exact display names are stronger than fuzzy/substring matches. Collapse
    # duplicate records that resolve to the same executable; distinct
    # installations remain genuinely ambiguous.
    exact_name_entries = [
        entry for entry in index.entries
        if entry.name.strip().casefold() == cleaned
    ]
    exact_name_executables = {
        entry.executable_key: entry for entry in exact_name_entries
    }
    if len(exact_name_executables) == 1:
        entry = next(iter(exact_name_executables.values()))
        return Resolution("resolved", application=entry,
                          matches=(Match(entry, 1.0, "exact_name"),),
                          reason="exact_name")
    if len(exact_name_executables) > 1:
        matches = tuple(
            Match(entry, 1.0, "exact_name")
            for entry in exact_name_executables.values()
        )
        return Resolution("ambiguous", matches=matches,
                          reason=f"'{query}' matches multiple installed applications")

    scored = []
    for entry in index.entries:
        match = _score(cleaned, entry)
        if match.score > 0.0:
            scored.append(match)

    if not scored:
        return Resolution("not_found", reason=f"No installed application matches '{query}'")

    scored.sort(key=lambda m: (-m.score, len(m.application.name), m.application.name.lower()))
    best = scored[0]

    rivals = [m for m in scored if best.score - m.score < 0.03]
    if len(rivals) > 1:
        executables = {m.application.key for m in rivals}
        if len(executables) > 1:
            return Resolution(
                "ambiguous",
                application=best.application,
                matches=tuple(rivals),
                reason=(
                    f"'{query}' matches multiple applications: "
                    + ", ".join(sorted(m.application.name for m in rivals))
                ),
            )

    if best.score >= 0.6:
        return Resolution("resolved", application=best.application,
                          matches=(best,), reason=best.strategy)

    return Resolution(
        "not_found",
        matches=tuple(scored[:3]),
        reason=f"No installed application matches '{query}'",
    )


class ApplicationRegistry:
    """Cached, thread-safe application index shared by the tool layer."""

    def __init__(self, ttl_seconds: float = 1800.0, *, index_builder=None):
        self.ttl = max(0.0, float(ttl_seconds))
        self._index_builder = index_builder or build_index
        self._index: Optional[ApplicationIndex] = None
        self._built_at = 0.0
        self._last_changes = {"added": [], "removed": [], "source_status": {}}
        self._lock = threading.RLock()

    def _refresh_locked(self) -> ApplicationIndex:
        previous = self._index
        current = self._index_builder()
        if previous is not None:
            # An unavailable source is not evidence that its last-known apps
            # were removed. Keep those entries unless another source rediscovered them.
            for entry in previous.entries:
                status = current.source_status.get(entry.source, {}).get("status")
                if status != "complete" and entry.key not in current._by_key:
                    current.add(entry)
            added = [item for item in current.entries if item.key not in previous._by_key]
            removed = []
            all_sources_complete = bool(current.source_status) and all(
                item.get("status") == "complete" for item in current.source_status.values()
            )
            if all_sources_complete:
                removed = [item for item in previous.entries if item.key not in current._by_key]
            self._last_changes = {
                "added": [item.name for item in added],
                "removed": [item.name for item in removed],
                "source_status": dict(current.source_status),
            }
        else:
            self._last_changes = {
                "added": [], "removed": [], "source_status": dict(current.source_status),
            }
        self._index = current
        self._built_at = time.monotonic()
        return current

    def index(self, refresh: bool = False) -> ApplicationIndex:
        with self._lock:
            stale = (
                self._index is None
                or (self.ttl > 0 and (time.monotonic() - self._built_at) >= self.ttl)
            )
            if refresh or stale:
                return self._refresh_locked()
            return self._index

    def refresh(self) -> dict:
        """Refresh the shared index and return source-aware inventory changes."""
        with self._lock:
            self._refresh_locked()
            return {
                **self._last_changes,
                "refreshed_at": self._built_at,
            }

    def resolve(self, query: str, refresh: bool = False) -> Resolution:
        return resolve(query, self.index(refresh=refresh))


application_registry = ApplicationRegistry()


def disambiguate_application_matches(query: str, matches) -> Optional[DiscoveredApplication]:
    """Disambiguate duplicate Windows shims/entries for the same application.

    Returns a preferred DiscoveredApplication when all non-packaged matches share
    the same executable basename (e.g., System32/Windows/WindowsApps notepad.exe),
    or None when matches represent genuinely distinct applications.
    """
    apps = [getattr(item, "application", item) for item in (matches or ())]
    apps = [app for app in apps if isinstance(app, DiscoveredApplication)]
    if len(apps) < 2:
        return apps[0] if apps else None

    cleaned_query = str(query or "").strip().casefold()
    non_packaged = [app for app in apps if app.source != "packaged"]
    packaged = [app for app in apps if app.source == "packaged"]
    if not non_packaged:
        return None
    basenames = {os.path.basename(app.executable).casefold() for app in non_packaged}
    if len(basenames) != 1:
        return None
    if packaged and any(app.name.strip().casefold() != cleaned_query for app in packaged):
        return None

    def _rank(app: DiscoveredApplication) -> tuple[int, str]:
        exe = app.executable.casefold()
        if app.source == "app_paths":
            tier = 0
        elif app.source == "start_menu":
            tier = 1
        elif "\\system32\\" in exe or "/system32/" in exe:
            tier = 2
        elif "\\program files" in exe or "/program files" in exe:
            tier = 3
        elif app.source == "uninstall":
            tier = 4
        elif app.source == "path" and "windowsapps" not in exe:
            tier = 5
        elif app.source == "path":
            tier = 6
        elif app.source == "packaged":
            tier = 7
        else:
            tier = 8
        return (tier, exe)

    return min(apps, key=_rank)


def resolve_application(app_name: str) -> Optional[DiscoveredApplication]:
    """Resolve an application name, returning ``None`` when not installed."""
    outcome = application_registry.resolve(app_name)
    if outcome.status == "resolved":
        return outcome.application
    logger.info(
        "Application '%s' not resolved (%s): %s",
        app_name, outcome.status, outcome.reason,
    )
    return None
