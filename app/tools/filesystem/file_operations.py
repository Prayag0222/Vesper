import os
import shutil
import ctypes
import hashlib
import tempfile
from pathlib import Path
from typing import Optional

from app.tools.filesystem.path_validation import (
    is_blocked as _is_blocked,
    validate_windows_path as _validate_windows_path,
    is_reparse_or_symlink as _is_reparse_or_symlink,
    path_chain_has_reparse as _path_chain_has_reparse,
    protected_delete_target as _protected_delete_target_module,
    is_sensitive_path as _is_sensitive_path,
    normalize_drive_path,
)
from app.tools.filesystem.errors import classify_os_error as _classify_os_error
from app.tools.filesystem.locking import (
    acquire_file_lock as _acquire_file_lock,
    canonical_lock_path as _canonical_lock_path,
)
from app.tools.filesystem.atomic_operations import (
    ATOMIC_WRITE_ERRORS,
    calculate_file_hash as _calculate_file_hash,
    temporary_file_cleanup as _temporary_file_cleanup,
    safe_os_replace as _safe_os_replace,
    bounded_unlink as _bounded_unlink,
    bounded_rmdir as _bounded_rmdir,
    atomic_replace_locked as _atomic_replace_locked,
    atomic_write as _atomic_write,
)

SKIPPED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "windows", "program files", "program files (x86)", "programdata"}
SYSTEM_DIR_NAMES = {".git", ".venv", "venv", "node_modules", "__pycache__", "windows", "program files", "program files (x86)", "programdata"}
CREDENTIAL_MARKERS = {".ssh", ".aws", ".azure", ".gnupg", "credentials", "secrets"}


def _is_case_insensitive_destination_collision(parent: Path, name: str) -> bool:
    if os.name != "nt":
        return False
    try:
        expected = str(name).casefold()
        return any(child.name.casefold() == expected for child in parent.iterdir())
    except OSError:
        return False


def read_clipboard():
    try:
        import importlib
        pyperclip = importlib.import_module("pyperclip")
        text = pyperclip.paste()
        return {"ok": True, "text": str(text or ""), "characters": len(str(text or ""))}
    except Exception:
        return {"ok": False, "error": "Clipboard unavailable"}


def _get_shell_folder(folder_name: str):
    if os.name != "nt":
        return None
    buffer = ctypes.create_unicode_buffer(1024)
    try:
        if hasattr(ctypes, "windll"):
            result = ctypes.windll.shell32.SHGetFolderPathW(
                None, 0, None, 0, buffer
            )
            if result == 0:
                path = Path(buffer.value)
                if path.exists():
                    return path
    except Exception:
        pass
    fallback = Path(os.path.expanduser("~")) / folder_name
    return fallback if fallback.exists() else None


def get_desktop_path():
    if os.name == "nt":
        try:
            import importlib
            winshell = importlib.import_module("winshell")
            value = winshell.desktop()
            if value:
                path = Path(value)
                if path.exists():
                    return path.resolve()
        except Exception:
            pass
        buffer = ctypes.create_unicode_buffer(1024)
        try:
            if hasattr(ctypes, "windll"):
                result = ctypes.windll.shell32.SHGetFolderPathW(
                    None, 0, None, 0, buffer
                )
                if result == 0:
                    path = Path(buffer.value)
                    if path.exists():
                        return path.resolve()
        except Exception:
            pass
    return (Path(os.path.expanduser("~")) / "Desktop").resolve()


def _safe_user_roots():
    home = Path(os.path.expanduser("~")).resolve()
    roots = [home]
    desktop = get_desktop_path()
    for folder in (desktop, _get_shell_folder("Personal"), _get_shell_folder("Downloads")):
        if isinstance(folder, Path) and folder.exists():
            roots.append(folder)
    roots = list(dict.fromkeys(root.resolve() for root in roots))
    drive_d = Path("D:/")
    if drive_d.exists():
        resolved_d = drive_d.resolve()
        if resolved_d not in roots:
            roots.append(resolved_d)
    return roots


def list_folder(path: str = "", limit: int = 200):
    if not path:
        roots = _safe_user_roots()
        entries = []
        seen = set()
        for root in roots:
            resolved = root.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            entries.append({"name": resolved.name or str(resolved), "path": str(resolved), "type": "folder"})
        return {"ok": True, "entries": entries, "count": len(entries)}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if not target.is_dir():
        return {"ok": False, "error": "Folder not found"}
    try:
        limit = max(1, min(1000, int(limit)))
    except Exception:
        limit = 200
    entries = []
    try:
        for child in sorted(target.iterdir(), key=lambda item: item.name.lower()):
            if child.name.lower() in SKIPPED_DIRS or child.name.lower() in CREDENTIAL_MARKERS:
                continue
            if _is_sensitive_path(child):
                continue
            entries.append({
                "name": child.name,
                "path": str(child),
                "type": "folder" if child.is_dir() else "file",
                "size": child.stat().st_size if child.is_file() else None,
            })
            if len(entries) >= limit:
                break
        return {"ok": True, "path": str(target), "entries": entries, "count": len(entries)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def search_files(query: str = "", root: str = "", limit: int = 100):
    query = str(query or "").strip().lower()
    limit = max(1, min(500, int(limit)))
    normalized_root = normalize_drive_path(root) if root else ""
    roots = [Path(normalized_root).expanduser()] if normalized_root else _safe_user_roots()
    matches = []
    for base in roots:
        try:
            base = base.resolve()
        except Exception:
            continue
        if not base.exists() or _is_blocked(base):
            continue
        try:
            for current, dirs, files in os.walk(str(base), topdown=True):
                dirs[:] = [d for d in dirs if d.lower() not in SKIPPED_DIRS and d.lower() not in CREDENTIAL_MARKERS]
                for name in files:
                    if query and query not in name.lower():
                        continue
                    path = Path(current) / name
                    if _is_blocked(path) or _is_sensitive_path(path):
                        continue
                    matches.append(str(path))
                    if len(matches) >= limit:
                        return {"ok": True, "matches": matches, "count": len(matches)}
        except Exception:
            continue
    return {"ok": True, "matches": matches, "count": len(matches)}


def read_file(path: str = "", max_chars: int = 20000, confirmed: bool = False):
    if not path:
        return {"ok": False, "error": "File path is required"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if _is_sensitive_path(target) and not confirmed:
        return {"ok": False, "status": "confirmation_required",
                "message": "Reading a sensitive file requires explicit confirmation"}
    if not target.is_file():
        return {"ok": False, "error": "File not found"}
    try:
        if target.suffix.lower() in {".pdf", ".doc", ".docx", ".exe", ".dll", ".png", ".jpg", ".jpeg", ".zip"}:
            return inspect_file(str(target), confirmed=confirmed)
        max_chars = max(1, min(100000, int(max_chars)))
        extra = False
        chunks = []
        remaining = max_chars + 1
        with target.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            while remaining > 0:
                chunk = handle.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
        sampled = "".join(chunks)
        if len(sampled) > max_chars:
            extra = True
            sampled = sampled[:max_chars]
        return {"ok": True, "path": str(target), "text": sampled,
                "truncated": extra or target.stat().st_size > max_chars,
                "bytes_read": min(target.stat().st_size, max_chars),
                "size": target.stat().st_size,
                "characters": len(sampled)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def write_file(path: str = "", text: str = "", append: bool = False, confirmed: bool = False,
               expected_hash: Optional[str] = None, expected_sha256: Optional[str] = None,
               expected_content: Optional[bytes] = None, lock_timeout: Optional[float] = None):
    if not path:
        return {"ok": False, "error": "File path is required"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if not target.exists():
        pass
    elif target.is_dir():
        return {"ok": False, "error": "Path is a folder"}
    elif target.stat().st_size > 0 and not append and not confirmed:
        return {"ok": False, "status": "confirmation_required",
                "tool": "write_file", "path": str(target),
                "message": "Overwriting an existing non-empty file requires confirmation"}
    return _atomic_write(
        path,
        text,
        append,
        expected_hash=expected_hash,
        expected_sha256=expected_sha256,
        expected_content=expected_content,
        lock_timeout=lock_timeout,
    )


def create_directory(path: str = "", confirmed: bool = False):
    operation = "create_directory"
    if not path:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Directory path is required", "error_code": "invalid_path"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Blocked path", "error_code": "blocked_path",
                "path": str(target)}
    if _path_chain_has_reparse(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "A parent path is a symbolic link or reparse point",
                "error_code": "reparse_point", "path": str(target)}
    if target.exists():
        if target.is_dir():
            return {"ok": False, "status": "destination_conflict", "operation": operation,
                    "error": "Destination directory already exists",
                    "error_code": "destination_exists", "path": str(target)}
        return {"ok": False, "status": "destination_conflict", "operation": operation,
                "error": "Destination path is occupied by a file",
                "error_code": "destination_exists", "path": str(target)}
    try:
        target.mkdir(parents=True, exist_ok=False)
        return {"ok": True, "status": "succeeded", "operation": operation,
                "path": str(target), "verified": target.is_dir(),
                "created_items": 1}
    except FileExistsError:
        return {"ok": False, "status": "destination_conflict", "operation": operation,
                "error": "Destination directory was created concurrently",
                "error_code": "destination_exists", "path": str(target)}
    except PermissionError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "access_denied",
                "path": str(target)}
    except OSError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": _classify_os_error(exc),
                "path": str(target)}


def create_file(path: str = "", text: str = "", confirmed: bool = False):
    if not path:
        return {"ok": False, "error": "File path is required"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if target.exists() or _is_case_insensitive_destination_collision(target.parent, target.name):
        if target.is_dir():
            return {"ok": False, "error": "Path is a folder"}
        return {"ok": False, "status": "failed", "error": "File already exists",
                "error_code": "create_exists"}

    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _canonical_lock_path(target)
    temp_fd = -1
    temp_path = None
    reservation_fd = -1
    reservation_created = False
    try:
        with _acquire_file_lock(str(lock_path)):
            if target.exists() or _is_case_insensitive_destination_collision(target.parent, target.name):
                return {"ok": False, "status": "failed",
                        "error": "File already exists",
                        "error_code": "create_exists"}
            try:
                reservation_fd = os.open(
                    str(target),
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o666,
                )
                reservation_created = True
            except FileExistsError:
                return {"ok": False, "status": "failed",
                        "error": "File already exists",
                        "error_code": "create_exists"}

            temp_fd, temp_path = tempfile.mkstemp(
                dir=str(target.parent), prefix=".vesper_create_", suffix=".tmp"
            )
            payload = str(text or "").encode("utf-8")
            with os.fdopen(temp_fd, "wb") as temp_file:
                temp_fd = -1
                temp_file.write(payload)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.chmod(temp_path, 0o666)

            if target.stat().st_size != 0:
                _temporary_file_cleanup(temp_path)
                temp_path = None
                try:
                    _bounded_unlink(target)
                except OSError:
                    pass
                reservation_created = False
                return {"ok": False, "status": "conflict",
                        "error": "File changed after exclusive creation",
                        "error_code": "external_modified"}

            os.close(reservation_fd)
            reservation_fd = -1
            try:
                _safe_os_replace(temp_path, target)
                temp_path = None
            except Exception as exc:
                _temporary_file_cleanup(temp_path)
                temp_path = None
                try:
                    target.unlink()
                except OSError:
                    pass
                reservation_created = False
                error_code = "permission_denied" if isinstance(exc, PermissionError) else "replacement_failed"
                return {"ok": False, "status": "failed",
                        "error": "Atomic replacement failed" if error_code == "replacement_failed" else str(exc),
                        "error_code": error_code}

            reservation_created = False
            return {"ok": True, "created": True, "path": str(target),
                    "size": target.stat().st_size,
                    "sha256": _calculate_file_hash(str(target))}
    except TimeoutError as exc:
        if reservation_fd != -1:
            try:
                os.close(reservation_fd)
            except OSError:
                pass
        if reservation_created:
            try:
                target.unlink()
            except OSError:
                pass
        _temporary_file_cleanup(temp_path)
        return {"ok": False, "status": "failed",
                "error": str(exc), "error_code": "lock_timeout"}
    except Exception as exc:
        if reservation_fd != -1:
            try:
                os.close(reservation_fd)
            except OSError:
                pass
        if reservation_created:
            try:
                target.unlink()
            except OSError:
                pass
        _temporary_file_cleanup(temp_path)
        error_code = "permission_denied" if isinstance(exc, PermissionError) else "unknown_error"
        return {"ok": False, "status": "failed",
                "error": str(exc), "error_code": error_code}
    finally:
        if temp_fd != -1:
            try:
                os.close(temp_fd)
            except OSError:
                pass
        if reservation_fd != -1:
            try:
                os.close(reservation_fd)
            except OSError:
                pass
        _temporary_file_cleanup(temp_path)


def inspect_file(path: str = "", confirmed: bool = False):
    if not path:
        return {"ok": False, "error": "File path is required"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if _is_sensitive_path(target) and not confirmed:
        return {"ok": False, "status": "confirmation_required",
                "message": "Inspecting a sensitive file requires explicit confirmation"}
    if not target.is_file():
        return {"ok": False, "error": "File not found"}
    try:
        stat = target.stat()
        if target.suffix.lower() == ".pdf":
            result = extract_pdf_text(str(target), max_pages=5, confirmed=confirmed)
            result.update(path=str(target), size=stat.st_size)
            return result
        return {"ok": True, "path": str(target), "name": target.name,
                "suffix": target.suffix, "size": stat.st_size,
                "binary": target.suffix.lower() not in {".txt", ".md", ".py", ".json", ".csv", ".xml", ".html", ".css", ".js", ".ts", ".log"}}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def extract_pdf_text(path: str = "", max_pages: int = 20, chunk_chars: int = 4000,
                     confirmed: bool = False):
    if not path:
        return {"ok": False, "error": "PDF path is required"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "error": "Blocked path"}
    if _is_sensitive_path(target) and not confirmed:
        return {"ok": False, "status": "confirmation_required",
                "message": "Extracting sensitive content requires explicit confirmation"}
    if not target.is_file():
        return {"ok": False, "error": "PDF not found"}
    text = ""
    try:
        reader = None
        try:
            pypdf = __import__("importlib").import_module("pypdf")
            reader = pypdf.PdfReader(str(target))
        except Exception:
            try:
                py_pdf = __import__("importlib").import_module("PyPDF2")
                reader = py_pdf.PdfReader(str(target))
            except Exception:
                reader = None
        if reader is None:
            raise ImportError("PDF library unavailable")
        for page in reader.pages[:max_pages]:
            try:
                text += (page.extract_text() or "") + "\n"
            except Exception:
                continue
    except Exception:
        try:
            fitz = __import__("importlib").import_module("fitz")
            with fitz.open(str(target)) as document:
                for page in document[:max_pages]:
                    text += page.get_text() + "\n"
        except Exception as exc:
            return {"ok": False, "error": "PDF extraction unavailable"}
    chunk_chars = max(500, min(10000, int(chunk_chars)))
    chunks = [text[index:index + chunk_chars] for index in range(0, len(text), chunk_chars)]
    return {"ok": True, "path": str(target), "text": text[:chunk_chars],
            "chunks": chunks, "chunk_count": len(chunks), "characters": len(text)}

