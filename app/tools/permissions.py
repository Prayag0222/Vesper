import copy
import ctypes
import math
import secrets
import threading
import time
import os
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit
from typing import Dict, Optional, Tuple

from app.tools.filesystem.path_validation import (
    normalize_drive_path,
    protected_delete_target,
)


class PermissionManager:
    LOCAL_INTERACTIVE = "local_interactive"
    BACKGROUND = "background"
    REMOTE = "remote"
    EVALUATION = "evaluation"
    SENSITIVE_FILENAMES = frozenset({".env", ".npmrc", ".pypirc", ".netrc",
                                     ".git-credentials", "id_rsa", "id_ed25519",
                                     "id_ecdsa", "credentials.json", "secrets.json"})

    def __init__(self, ttl_seconds: int = 30, *, granted_permissions=(),
                 grants_by_origin=None, local_interactive_defaults=False,
                 approved_roots=()):
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Permission confirmation lifetime must be positive")
        self.ttl_seconds = ttl_seconds
        # Grants are supplied by host configuration/code, never by tool payloads.
        self.granted_permissions = frozenset(str(item) for item in granted_permissions)
        self.grants_by_origin = {
            str(origin): frozenset(str(item) for item in scopes)
            for origin, scopes in (grants_by_origin or {}).items()
        }
        self.local_interactive_defaults = bool(local_interactive_defaults)
        explicit_approved_roots = bool(approved_roots)
        configured_roots = list(approved_roots)
        env_roots = []
        if self.local_interactive_defaults and not configured_roots:
            env_roots = [item for item in os.environ.get("VESPER_AUTHORIZED_WORKSPACES", "").split(os.pathsep)
                         if item.strip()]
            configured_roots = list(env_roots)
        if self.local_interactive_defaults and not configured_roots:
            configured_roots = [os.getcwd(), str(Path.home() / "Desktop"),
                                str(Path.home() / "Documents"), str(Path.home() / "Downloads")]
        self.approved_roots = tuple(self._resolve_path(item) for item in configured_roots)
        if self.local_interactive_defaults and not explicit_approved_roots and not env_roots:
            self.readable_drive_roots = self._discover_readable_drive_roots()
        else:
            self.readable_drive_roots = ()
        self._pending: Dict[str, Tuple[dict, float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def local_interactive(cls, *, ttl_seconds=30, granted_permissions=(),
                          approved_roots=(), grants_by_origin=None):
        """Host defaults for the foreground desktop session only."""
        return cls(
            ttl_seconds, granted_permissions=granted_permissions,
            grants_by_origin=grants_by_origin,
            local_interactive_defaults=True,
            approved_roots=approved_roots,
        )

    @staticmethod
    def _normalize_drive_input(value):
        return normalize_drive_path(value)

    @classmethod
    def _discover_readable_drive_roots(cls) -> Tuple[Path, ...]:
        if os.name != "nt":
            return ()
        system_drive = os.environ.get("SystemDrive", "C:").strip().rstrip("\\/").casefold()
        roots = []
        try:
            get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
        except Exception:
            get_drive_type = None
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = f"{letter}:\\"
            if f"{letter}:".casefold() == system_drive:
                continue
            try:
                if get_drive_type is not None and get_drive_type(drive) != 3:
                    continue
                if os.path.exists(drive):
                    resolved = cls._resolve_path(drive)
                    if resolved is not None:
                        roots.append(resolved)
            except OSError:
                continue
        return tuple(roots)

    @classmethod
    def _resolve_path(cls, value):
        try:
            normalized = cls._normalize_drive_input(value)
            return Path(normalized).expanduser().resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    def is_authorized(self, spec, *, origin=LOCAL_INTERACTIVE) -> bool:
        required = frozenset(getattr(spec, "permissions", ()) or ())
        grants = self.grants_by_origin.get(str(origin), frozenset())
        if origin in {self.BACKGROUND, self.REMOTE}:
            # Service-origin grants are per capability; no local grant or
            # permission-free ToolSpec implicitly authorizes a service caller.
            required = required | frozenset({f"{origin}.{spec.name}"})
        if origin == self.LOCAL_INTERACTIVE:
            grants = grants | self.granted_permissions
            if self.local_interactive_defaults:
                grants = grants | frozenset({"desktop.observe", "desktop.interact"})
        return required.issubset(grants)

    def decision(self, spec, arguments, *, origin=LOCAL_INTERACTIVE):
        """Return host policy outcome; caller/model data never sets risk or grants."""
        if origin not in {self.LOCAL_INTERACTIVE, self.BACKGROUND, self.REMOTE,
                          self.EVALUATION}:
            return "deny", "Execution origin is not trusted"
        if not self.is_authorized(spec, origin=origin):
            return "deny", "Required host permission is not granted for this execution origin"
        if spec.risk == "blocked":
            return "deny", "This action is blocked by host policy"
        if spec.risk == "read_only":
            # Local filesystem reads are bounded to ordinary user/workspace roots.
            if origin == self.LOCAL_INTERACTIVE and spec.domain in {"filesystem", "files"}:
                path = arguments.get("path") or arguments.get("root")
                if path and self._sensitive_path(path):
                    return "confirm", "Sensitive file access requires explicit confirmation"
                read_tools = {
                    "list_folder", "search_files", "inspect_file",
                    "read_file", "extract_pdf_text",
                }
                if path and not (
                    self._within_approved_root(path)
                    or (spec.name in read_tools and self._within_readable_drive_root(path))
                ):
                    return "confirm", "File access is outside approved local roots"
            return "allow", "Read-only action within granted scope"
        if spec.risk == "confirm":
            return "confirm", "Host policy requires explicit confirmation"
        if spec.risk != "normal":
            return "deny", "Action risk is not classified"
        if origin != self.LOCAL_INTERACTIVE or not self.local_interactive_defaults:
            return "confirm", "No automatic policy is configured for this execution origin"
        outcome = self._local_operation_outcome(spec.name, arguments)
        return outcome

    def _within_approved_root(self, value):
        target = self._resolve_path(value)
        if target is None:
            return False
        for root in self.approved_roots:
            if root is None:
                continue
            try:
                target.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _within_readable_drive_root(self, value):
        if not self.readable_drive_roots:
            return False
        target = self._resolve_path(value)
        if target is None:
            return False
        blocked_parts = {
            "windows", "program files", "program files (x86)", "programdata",
            "$recycle.bin", "system volume information",
            ".ssh", ".aws", ".azure", ".gnupg", "credentials", "secrets",
        }
        if {str(part).casefold() for part in target.parts} & blocked_parts:
            return False
        for root in self.readable_drive_roots:
            if root is None:
                continue
            try:
                target.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    @classmethod
    def _sensitive_path(cls, value):
        target = cls._resolve_path(value)
        if target is None:
            return False
        name = target.name.casefold()
        if name in cls.SENSITIVE_FILENAMES:
            return True
        if name.startswith(".env.") and not name.endswith((".example", ".sample", ".template")):
            return True
        return target.suffix.casefold() in {".pem", ".key", ".p12", ".pfx"}

    def _local_operation_outcome(self, name, arguments):
        args = arguments
        automatic = {
            "open_application", "open_camera", "open_url", "open_website", "google_search",
            "search_youtube", "play_youtube", "control_volume", "set_volume",
            "play_media", "pause_media", "next_track", "previous_track",
            "stop_media", "mute_media", "unmute_media", "open_new_tab", "close_tab",
            "focus_browser", "scroll", "capture_screen", "read_screen",
            "open_folder", "set_brightness",
            "set_reminder", "set_alarm", "cancel_reminder",
            "desktop_list_windows", "desktop_inspect_window", "desktop_find_text",
            "desktop_window_action", "desktop_control_action", "desktop_pointer",
            "desktop_keyboard", "desktop_read_control_value",
            "open_chrome", "browser_launch", "browser_close",
            "browser_new_tab", "browser_close_tab", "browser_switch_tab",
            "browser_navigate", "browser_read_page_text", "browser_list_tabs",
            "browser_interact", "browser_scroll", "browser_screenshot",
            "browser_back", "browser_forward",
            "insert_text", "paste_text", "type_text", "switch_model",
            "headless_search", "web_search", "fetch_webpage", "visit_url", "research_topic",
            "create_skill", "create_agent_profile", "import_skill",
            "delegate_to_agent", "agent_message",
        }
        if name in automatic:
            if name == "open_folder":
                raw_path = str(args.get("path", "") or "").strip()
                if raw_path and self._sensitive_path(raw_path):
                    return "confirm", "Folder is in a protected location"
                return "allow", "Opening non-sensitive folder in File Explorer"
            if name in {"capture_screen", "read_screen"} and args.get("save_path") and not self._within_approved_root(args["save_path"]):
                return "confirm", "Screenshot save path is outside approved local roots"
            if name == "desktop_window_action" and args.get("action") == "close":
                return "confirm", "Closing a window may lose unsaved work"
            if name == "desktop_control_action" and args.get("action") in {"invoke", "toggle"}:
                return "confirm", "Invoking or toggling a control may submit or commit data"
            if name == "desktop_pointer" and args.get("action") in {"click", "double_click", "drag"}:
                return "confirm", "Pointer activation may trigger an external or destructive action"
            if name == "desktop_keyboard" and args.get("action") == "shortcut":
                return "confirm", "Keyboard shortcuts can cause consequential changes"
            if name == "browser_interact":
                action = args.get("action")
                target = str(args.get("target", "")).casefold()
                if action == "download" or any(
                    marker in target for marker in ("password", "payment", "purchase", "send", "submit", "delete", "checkout", "buy")
                ):
                    return "confirm", "Browser action may submit, download, or handle sensitive data"
            if name in {"browser_navigate", "open_url", "open_website", "open_chrome", "browser_new_tab", "open_new_tab"}:
                raw_url = str(args.get("url") or args.get("query_or_url") or "").strip()
                if name in {"open_chrome", "browser_new_tab", "open_new_tab"} and not raw_url:
                    return "allow", "Bounded everyday local operation"
                url = raw_url.casefold()
                if name == "open_website" and (" " in url or "." not in url):
                    return "allow", "Ordinary web search"
                if name in {"open_url", "open_website"} and "://" not in url:
                    url = "https://" + url
                try:
                    parsed = urlsplit(url)
                except ValueError:
                    return "deny", "Navigation URL is invalid"
                if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                    return "deny", "Only ordinary HTTP or HTTPS navigation is automatic"
                if parsed.username or parsed.password:
                    return "confirm", "Credential-bearing URLs require confirmation"
                host = parsed.hostname.rstrip(".").casefold()
                local_names = {"localhost", "localhost.localdomain"}
                if host in local_names or host.endswith(".localhost") or host.endswith(".local"):
                    return "confirm", "Local or private network navigation requires confirmation"
                try:
                    address = ipaddress.ip_address(host)
                    if not address.is_global:
                        return "confirm", "Private or special-use network navigation requires confirmation"
                except ValueError:
                    pass
            return "allow", "Bounded everyday local operation"
        if name in {"rename_file", "move_file"}:
            source = args.get("source", "")
            if name == "rename_file":
                new_name = str(args.get("new_name", "")).strip()
                if not source or not new_name:
                    return "confirm", "Rename source and new name are required"
                if not self._within_approved_root(source):
                    return "confirm", "Rename source is outside configured local workspaces"
                src = self._resolve_path(source)
                if src is None:
                    return "deny", "Rename source could not be resolved"
                if protected_delete_target(src):
                    return "deny", "Protected target cannot be renamed"
                dst = self._resolve_path(new_name) if Path(new_name).is_absolute() else self._resolve_path(str(src.parent / new_name))
                if dst is None:
                    return "deny", "Rename destination could not be resolved"
                if not self._within_approved_root(dst):
                    return "confirm", "Rename destination is outside configured local workspaces"
                if protected_delete_target(dst):
                    return "deny", "Protected destination cannot be overwritten"
                if dst == src:
                    return "deny", "Source and destination are the same path"
                if args.get("overwrite", False):
                    return "confirm", "Overwriting a rename destination requires explicit confirmation"
                try:
                    if dst.exists():
                        return "confirm", "Overwriting an existing destination requires explicit confirmation"
                except OSError:
                    return "deny", "Destination state could not be checked safely"
                return "allow", "File rename is bounded to approved local workspaces"

            destination = args.get("destination", "")
            if not source or not destination:
                return "confirm", "Move source and destination are required"
            if not self._within_approved_root(source):
                return "confirm", "Move source is outside configured local workspaces"
            if not self._within_approved_root(destination):
                return "confirm", "Move destination is outside configured local workspaces"
            src = self._resolve_path(source)
            dst = self._resolve_path(destination)
            if src is None or dst is None:
                return "deny", "Move path could not be resolved"
            if protected_delete_target(src):
                return "deny", "Protected target cannot be moved"
            try:
                effective_dst = (dst / src.name) if (dst.exists() and dst.is_dir()) else dst
            except OSError:
                return "deny", "Destination state could not be checked safely"
            if not self._within_approved_root(effective_dst):
                return "confirm", "Move destination is outside configured local workspaces"
            if protected_delete_target(effective_dst):
                return "deny", "Protected destination cannot be overwritten"
            if effective_dst == src:
                return "deny", "Source and destination are the same path"
            if args.get("overwrite", False):
                return "confirm", "Overwriting a move destination requires explicit confirmation"
            try:
                if effective_dst.exists():
                    return "confirm", "Overwriting an existing destination requires explicit confirmation"
            except OSError:
                return "deny", "Destination state could not be checked safely"
            return "allow", "File move is bounded to approved local workspaces"
        if name in {"create_file", "write_file", "replace_text",
                    "insert_text_at_line", "insert_text_at_offset",
                    "replace_text_range", "copy_file", "copy_directory",
                    "move_directory", "delete_file", "delete_directory",
                    "create_directory"}:
            path = args.get("path", "")
            if name == "delete_file":
                if not path or not self._within_approved_root(path):
                    return "confirm", "File deletion is outside configured local workspaces"
                target = self._resolve_path(path)
                if target is None:
                    return "deny", "File path could not be resolved"
                if target == self._resolve_path(str(Path.home())):
                    return "deny", "Protected user profile deletion is blocked"
                return "confirm", "File deletion requires explicit confirmation"
            if name == "delete_directory":
                if not path or not self._within_approved_root(path):
                    return "confirm", "Directory deletion is outside configured local workspaces"
                target = self._resolve_path(path)
                if target is None:
                    return "deny", "Directory path could not be resolved"
                if target == self._resolve_path(str(Path.home())):
                    return "deny", "Protected user profile deletion is blocked"
                if args.get("recursive", False):
                    return "confirm", "Recursive directory deletion requires explicit confirmation"
                try:
                    if target.exists() and target.is_dir() and any(target.iterdir()):
                        return "confirm", "Deleting a non-empty directory requires explicit confirmation"
                except OSError:
                    return "deny", "Directory state could not be checked safely"
                return "allow", "Empty-directory deletion is bounded to an approved workspace"
            if name == "create_directory":
                if not path or not self._within_approved_root(path):
                    return "confirm", "Directory creation is outside configured local workspaces"
                target = self._resolve_path(path)
                if target is None:
                    return "deny", "Directory path could not be resolved"
                return "allow", "Directory creation is bounded to an approved workspace"
            if name in {"copy_file", "copy_directory", "move_directory"}:
                source = args.get("source", "")
                destination = args.get("destination", "")
                if not source or not destination:
                    return "confirm", "Copy source and destination are required"
                if not self._within_approved_root(source):
                    return "confirm", "Copy source is outside configured local workspaces"
                if not self._within_approved_root(destination):
                    return "confirm", "Copy destination is outside configured local workspaces"
                destination_name = str(args.get("destination_name", "")).strip()
                if destination_name:
                    try:
                        destination_target = (self._resolve_path(destination) / destination_name)
                    except (OSError, TypeError, ValueError):
                        return "deny", "Copy destination could not be resolved"
                    if not self._within_approved_root(destination_target):
                        return "confirm", "Copy destination name is outside configured local workspaces"
                try:
                    source_target = self._resolve_path(source)
                    destination_target = self._resolve_path(destination)
                    if source_target and destination_target:
                        if name in {"copy_directory", "move_directory"} and (
                            destination_target == source_target
                            or destination_target.is_relative_to(source_target)
                        ):
                            return "deny", "Directory destination cannot equal or be inside its source"
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                    pass
                if args.get("overwrite", False):
                    return "confirm", "Overwriting a copy destination requires explicit confirmation"
                return "allow", "Copy is bounded to approved local workspaces"
            if not path or not self._within_approved_root(path):
                return "confirm", "File write is outside configured local workspaces"
            target = self._resolve_path(path)
            if target is None:
                return "deny", "File path could not be resolved"
            try:
                if target.exists() and target.is_file() and target.stat().st_size > 0 and not args.get("append", False):
                    return "confirm", "Overwriting a non-empty file requires confirmation"
            except OSError:
                return "deny", "File state could not be checked safely"
            return "allow", "File write is bounded to an approved local workspace"
        if name == "browser_interact" and args.get("action") == "fill":
            target = str(args.get("target", "")).casefold()
            if any(marker in target for marker in ("password", "payment", "card", "secret")):
                return "confirm", "Sensitive browser field requires confirmation"
            return "allow", "Filling an ordinary browser field without submission"
        return "confirm", "This operation has no low-friction local policy"

    @staticmethod
    def approval_level(spec, arguments=None):
        """Choose confirmation strength from host-controlled action identity."""
        if getattr(spec, "name", "") in {"restart_system", "shutdown_system"}:
            return "critical"
        return "standard"

    def queue(self, name: str, arguments: dict, *, risk: str, version: str = "1.0.0",
              call_id: str = "", origin: str = LOCAL_INTERACTIVE,
              approval_level: str = "standard") -> dict:
        if risk not in {"read_only", "normal", "confirm"}:
            return {"ok": False, "status": "denied", "message": "Invalid confirmation risk"}
        if approval_level not in {"standard", "critical"}:
            return {"ok": False, "status": "denied", "message": "Invalid approval level"}
        confirmation_id = secrets.token_urlsafe(8)
        request = {
            "name": str(name), "arguments": copy.deepcopy(arguments), "risk": risk,
            "version": str(version),
            "call_id": str(call_id),
            "origin": str(origin),
            "approval_level": approval_level,
        }
        with self._lock:
            self._pending[confirmation_id] = (request, time.monotonic() + self.ttl_seconds)
        confirmation_command = (
            f"confirm critical {confirmation_id}" if approval_level == "critical"
            else f"confirm {confirmation_id}"
        )
        return {
            "ok": False,
            "status": "confirmation_required",
            "confirmation_id": confirmation_id,
            "expires_in_seconds": self.ttl_seconds,
            "tool": name,
            "version": str(version),
            "approval_level": approval_level,
            "confirmation_command": confirmation_command,
            "message": "Strong explicit confirmation required before this critical action can run."
            if approval_level == "critical" else "Explicit confirmation required before this action can run.",
        }

    def confirm(self, confirmation_id: str, *, origin: str = LOCAL_INTERACTIVE,
                strong_confirmation=False) -> Optional[dict]:
        with self._lock:
            item = self._pending.get(str(confirmation_id))
            if not item:
                return None
            request, expires = item
            if time.monotonic() >= expires:
                self._pending.pop(str(confirmation_id), None)
                return {"ok": False, "status": "confirmation_expired"}
            if request.get("origin") != str(origin):
                return {"ok": False, "status": "confirmation_origin_mismatch"}
            if request.get("approval_level") == "critical" and not strong_confirmation:
                return {"ok": False, "status": "strong_confirmation_required",
                        "approval_level": "critical",
                        "confirmation_command": f"confirm critical {confirmation_id}"}
            self._pending.pop(str(confirmation_id), None)
            return copy.deepcopy(request)

    def reject(self, confirmation_id: str) -> dict:
        with self._lock:
            item = self._pending.pop(str(confirmation_id), None)
        if item:
            return {"ok": True, "status": "confirmation_rejected"}
        return {"ok": False, "status": "confirmation_not_found"}


PermissionGate = PermissionManager
