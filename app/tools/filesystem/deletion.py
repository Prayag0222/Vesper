import os
from pathlib import Path

from app.tools.filesystem.path_validation import (
    is_blocked as _is_blocked,
    validate_windows_path as _validate_windows_path,
    is_reparse_or_symlink as _is_reparse_or_symlink,
    path_chain_has_reparse as _path_chain_has_reparse,
    protected_delete_target as _protected_delete_target_module,
    is_sensitive_path as _is_sensitive_path,
    normalize_drive_path,
)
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


def _protected_delete_target(target: Path) -> bool:
    if _is_blocked(target):
        return True
    if target.parent == target:
        return True
    try:
        if target == Path.home().resolve():
            return True
    except (OSError, RuntimeError):
        pass
    for protected in (
        Path.home(),
        Path(os.path.expanduser("~")) / "Desktop",
        Path(os.path.expanduser("~")) / "Documents",
        Path(os.path.expanduser("~")) / "Downloads",
    ):
        try:
            if target == protected.expanduser().resolve():
                return True
        except (OSError, RuntimeError):
            continue
    return False


def delete_file(path: str = "", confirmed: bool = False):
    operation = "delete_file"
    if not path:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "File path is required", "error_code": "invalid_path"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _protected_delete_target(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Protected filesystem target", "error_code": "protected_target",
                "path": str(target)}
    if _path_chain_has_reparse(target) or _is_reparse_or_symlink(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Symbolic links and reparse points are not supported",
                "error_code": "reparse_point", "path": str(target)}
    if not target.exists():
        return {"ok": False, "status": "not_found", "operation": operation,
                "error": "File not found", "error_code": "file_not_found",
                "path": str(target)}
    if not target.is_file():
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Target is not a file", "error_code": "invalid_target",
                "path": str(target)}
    if not confirmed:
        return {"ok": False, "status": "confirmation_required", "operation": operation,
                "tool": "delete_file",
                "error": "File deletion requires explicit confirmation",
                "error_code": "delete_confirmation_required",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": True}

    lock_path = _canonical_lock_path(target)
    try:
        with _acquire_file_lock(str(lock_path)):
            target.unlink()
        return {"ok": True, "status": "succeeded", "operation": operation,
                "path": str(target), "deleted_items": 1,
                "recoverable": False, "verified": not target.exists()}
    except TimeoutError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "lock_timeout",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": True}
    except PermissionError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "permission_denied",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": target.exists()}
    except OSError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "delete_failed",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": target.exists()}


def delete_directory(path: str = "", recursive: bool = False, confirmed: bool = False):
    operation = "delete_directory"
    if not path:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Directory path is required", "error_code": "invalid_path"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _protected_delete_target(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Protected filesystem target", "error_code": "protected_target",
                "path": str(target)}
    if _path_chain_has_reparse(target) or _is_reparse_or_symlink(target):
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Symbolic links and reparse points are not supported",
                "error_code": "reparse_point", "path": str(target)}
    if not target.exists():
        return {"ok": False, "status": "not_found", "operation": operation,
                "error": "Directory not found", "error_code": "directory_not_found",
                "path": str(target)}
    if not target.is_dir():
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Target is not a directory", "error_code": "invalid_target",
                "path": str(target)}

    try:
        entries = list(target.iterdir())
    except OSError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "permission_denied",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": target.exists()}

    if entries and not recursive:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": "Directory is not empty; recursive=true is required",
                "error_code": "directory_not_empty",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": True}

    if entries and not confirmed:
        return {"ok": False, "status": "confirmation_required", "operation": operation,
                "tool": "delete_directory",
                "error": "Recursive non-empty directory deletion requires explicit confirmation",
                "error_code": "recursive_delete_confirmation_required",
                "path": str(target), "deleted_items": 0,
                "recoverable": False, "verified": True}

    lock_path = _canonical_lock_path(target)
    deleted_items = 0
    try:
        with _acquire_file_lock(str(lock_path)):
            if not recursive:
                _bounded_rmdir(target)
                deleted_items = 1
            else:
                walk_errors = []

                def on_walk_error(exc):
                    walk_errors.append(exc)

                reparse_found = False
                for current, dirnames, filenames in os.walk(
                    target, topdown=True, onerror=on_walk_error, followlinks=False
                ):
                    current_path = Path(current)
                    if _is_reparse_or_symlink(current_path):
                        reparse_found = True
                        break
                    for dirname in dirnames:
                        child = current_path / dirname
                        if _is_reparse_or_symlink(child):
                            reparse_found = True
                            break
                    if reparse_found:
                        break
                    for filename in filenames:
                        child = current_path / filename
                        if _is_reparse_or_symlink(child):
                            reparse_found = True
                            break
                    if reparse_found:
                        break
                if reparse_found:
                    return {"ok": False, "status": "failed", "operation": operation,
                            "error": "A symbolic link or reparse point is within the target",
                            "error_code": "reparse_point",
                            "path": str(target), "deleted_items": 0,
                            "recoverable": False, "verified": target.exists()}
                if walk_errors:
                    return {"ok": False, "status": "failed", "operation": operation,
                            "error": "One or more directories could not be accessed",
                            "error_code": "source_read_failed",
                            "path": str(target), "deleted_items": 0,
                            "recoverable": False, "verified": target.exists()}

                for current, dirnames, filenames in os.walk(
                    target, topdown=False, onerror=on_walk_error, followlinks=False
                ):
                    current_path = Path(current)
                    for filename in filenames:
                        child = current_path / filename
                        try:
                            _bounded_unlink(child)
                            deleted_items += 1
                        except (PermissionError, OSError) as exc:
                            return {"ok": False, "status": "partial_failure",
                                    "operation": operation,
                                    "error": str(exc),
                                    "error_code": "permission_denied" if isinstance(exc, PermissionError) else "delete_failed",
                                    "path": str(target),
                                    "deleted_items": deleted_items,
                                    "recoverable": False,
                                    "verified": target.exists()}
                    for dirname in list(dirnames):
                        child = current_path / dirname
                        try:
                            _bounded_rmdir(child)
                            deleted_items += 1
                        except (PermissionError, OSError) as exc:
                            return {"ok": False, "status": "partial_failure",
                                    "operation": operation,
                                    "error": str(exc),
                                    "error_code": "permission_denied" if isinstance(exc, PermissionError) else "delete_failed",
                                    "path": str(target),
                                    "deleted_items": deleted_items,
                                    "recoverable": False,
                                    "verified": target.exists()}
                _bounded_rmdir(target)
        return {"ok": True, "status": "succeeded", "operation": operation,
                "path": str(target), "deleted_items": deleted_items,
                "recoverable": False, "verified": not target.exists()}
    except TimeoutError as exc:
        return {"ok": False, "status": "failed", "operation": operation,
                "error": str(exc), "error_code": "lock_timeout",
                "path": str(target), "deleted_items": deleted_items,
                "recoverable": False, "verified": target.exists()}
    except PermissionError as exc:
        return {"ok": False, "status": "partial_failure" if deleted_items else "failed",
                "operation": operation, "error": str(exc),
                "error_code": "permission_denied",
                "path": str(target), "deleted_items": deleted_items,
                "recoverable": False, "verified": target.exists()}
    except OSError as exc:
        return {"ok": False, "status": "partial_failure" if deleted_items else "failed",
                "operation": operation, "error": str(exc),
                "error_code": "delete_failed",
                "path": str(target), "deleted_items": deleted_items,
                "recoverable": False, "verified": target.exists()}

