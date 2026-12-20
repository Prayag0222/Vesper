import os
import hashlib
from pathlib import Path
from typing import Callable, Optional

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


def _detect_newline(text: str) -> str:
    if "\r\n" in text:
        return "\r\n"
    if "\n" in text:
        return "\n"
    if "\r" in text:
        return "\r"
    return "\r\n" if os.name == "nt" else "\n"


def _normalize_newlines(text: str, newline: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline)


def _decode_editable_bytes(raw: bytes) -> tuple[bytes, str, str]:
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    encoded = raw[len(bom):]
    try:
        text = encoded.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("encoding_error") from exc
    return bom, text, _detect_newline(text)


def _encode_editable_bytes(bom: bytes, text: str) -> bytes:
    return bom + text.encode("utf-8")


def _line_spans(text: str) -> list[tuple[int, int, int]]:
    if not text:
        return [(0, 0, 0)]
    spans = []
    start = 0
    index = 0
    while index < len(text):
        if text[index] == "\r":
            body_end = index
            end = index + 2 if index + 1 < len(text) and text[index + 1] == "\n" else index + 1
            spans.append((start, body_end, end))
            start = end
            index = end
        elif text[index] == "\n":
            spans.append((start, index, index + 1))
            start = index + 1
            index += 1
        else:
            index += 1
    if start < len(text) or (text.endswith(("\r", "\n"))):
        spans.append((start, len(text), len(text)))
    return spans


def _edit_text_locked(
    path: str,
    operation: str,
    transform: Callable[[str, str], str | dict[str, object]],
):
    if not path:
        return {"ok": False, "status": "failed", "error": "File path is required",
                "error_code": "invalid_path"}
    path = normalize_drive_path(path)
    target = Path(path).expanduser().resolve()
    if _is_blocked(target):
        return {"ok": False, "status": "failed", "error": "Blocked path",
                "error_code": "blocked_path"}
    if not target.exists():
        return {"ok": False, "status": "not_found", "error": "File not found",
                "error_code": "file_not_found", "path": str(target)}
    if target.is_dir():
        return {"ok": False, "status": "failed", "error": "Path is a folder",
                "error_code": "path_is_directory", "path": str(target)}

    lock_path = _canonical_lock_path(target)
    try:
        with _acquire_file_lock(str(lock_path)):
            raw = target.read_bytes()
            original_hash = hashlib.sha256(raw).hexdigest()
            try:
                bom, text, newline = _decode_editable_bytes(raw)
            except ValueError as exc:
                return {"ok": False, "status": "failed",
                        "error": "File is not valid UTF-8",
                        "error_code": str(exc), "path": str(target)}

            transformed = transform(text, newline)
            if isinstance(transformed, dict):
                if transformed.get("_control"):
                    result = dict(transformed)
                    result.pop("_control", None)
                    result.setdefault("operation", operation)
                    result.setdefault("path", str(target))
                    return result
                return {
                    "ok": False,
                    "status": "failed",
                    "error": "Text transformation returned an invalid result",
                    "error_code": "invalid_transform_result",
                    "operation": operation,
                    "path": str(target),
                }

            new_text = transformed
            payload = _encode_editable_bytes(bom, new_text)
            write_result = _atomic_replace_locked(target, payload, original_hash)
            if not write_result["ok"]:
                write_result.setdefault("operation", operation)
                write_result.setdefault("path", str(target))
                return write_result
            write_result.update({
                "ok": True,
                "status": "succeeded",
                "operation": operation,
                "path": str(target),
            })
            return write_result
    except TimeoutError as exc:
        return {"ok": False, "status": "failed", "error": str(exc),
                "error_code": "lock_timeout", "operation": operation, "path": str(target)}
    except (PermissionError, OSError) as exc:
        return {"ok": False, "status": "failed", "error": str(exc),
                "error_code": "permission_denied", "operation": operation, "path": str(target)}


def replace_text(path: str = "", search_text: str = "", replacement_text: str = "",
                 occurrence: Optional[int] = None, expected_match_count: Optional[int] = None,
                 confirmed: bool = False):
    if not isinstance(search_text, str) or search_text == "":
        return {"ok": False, "status": "failed", "operation": "replace_text",
                "error": "search_text must not be empty", "error_code": "invalid_search_text"}
    if not isinstance(replacement_text, str):
        return {"ok": False, "status": "failed", "operation": "replace_text",
                "error": "replacement_text must be text", "error_code": "invalid_replacement_text"}
    if occurrence is not None and (isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1):
        return {"ok": False, "status": "failed", "operation": "replace_text",
                "error": "occurrence must be a positive 1-based integer",
                "error_code": "invalid_occurrence"}
    if expected_match_count is not None and (
        isinstance(expected_match_count, bool)
        or not isinstance(expected_match_count, int)
        or expected_match_count < 0
    ):
        return {"ok": False, "status": "failed", "operation": "replace_text",
                "error": "expected_match_count must be a non-negative integer",
                "error_code": "invalid_match_count"}

    def transform(text, newline):
        positions = []
        start = 0
        while True:
            index = text.find(search_text, start)
            if index < 0:
                break
            positions.append(index)
            start = index + len(search_text)

        if expected_match_count is not None and len(positions) != expected_match_count:
            return {
                "_control": True,
                "ok": False,
                "status": "conflict",
                "error": "Expected match count does not match",
                "error_code": "match_count_mismatch",
                "expected_match_count": expected_match_count,
                "match_count": len(positions),
            }
        if not positions:
            return {
                "_control": True,
                "ok": False,
                "status": "not_found",
                "error": "Search text was not found",
                "error_code": "search_text_not_found",
                "match_count": 0,
                "affected_range": {"start": None, "end": None},
            }
        if occurrence is None and len(positions) > 1:
            return {
                "_control": True,
                "ok": False,
                "status": "ambiguous",
                "error": "Multiple matches exist; specify a 1-based occurrence",
                "error_code": "ambiguous_match",
                "match_count": len(positions),
            }
        selected = 0 if occurrence is None else occurrence - 1
        if selected >= len(positions):
            return {
                "_control": True,
                "ok": False,
                "status": "not_found",
                "error": "The requested occurrence does not exist",
                "error_code": "occurrence_not_found",
                "match_count": len(positions),
            }
        start_index = positions[selected]
        end_index = start_index + len(search_text)
        normalized_replacement = _normalize_newlines(replacement_text, newline)
        new_text = text[:start_index] + normalized_replacement + text[end_index:]
        selected_result = {
            "match_count": len(positions),
            "replaced_count": 1,
            "affected_range": {"start": start_index, "end": end_index, "inclusive": False},
            "occurrence": selected + 1,
        }
        setattr(transform, "_result", selected_result)
        return new_text

    def transform_wrapper(text, newline):
        nonlocal_result = getattr(transform_wrapper, "_result", None)
        result = transform(text, newline)
        if isinstance(result, dict):
            return result
        result_info = getattr(transform, "_result", None)
        setattr(transform_wrapper, "_result", result_info)
        return result

    return_result = _edit_text_locked(path, "replace_text", transform_wrapper)
    if return_result.get("ok"):
        return_result.update(getattr(transform_wrapper, "_result", {}))
    return return_result


def insert_text_at_line(path: str = "", text: str = "", line_number: Optional[int] = None,
                        confirmed: bool = False):
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 1:
        return {"ok": False, "status": "failed", "operation": "insert_text_at_line",
                "error": "line_number must be a positive 1-based integer",
                "error_code": "invalid_line_number"}
    if not isinstance(text, str):
        return {"ok": False, "status": "failed", "operation": "insert_text_at_line",
                "error": "text must be text", "error_code": "invalid_text"}

    def transform(current, newline):
        spans = _line_spans(current)
        if line_number > len(spans) + 1:
            return {
                "_control": True,
                "ok": False,
                "status": "failed",
                "error": "line_number is outside file line boundaries",
                "error_code": "line_number_out_of_range",
                "line_count": len(spans),
                "affected_range": {"start": None, "end": None},
            }
        normalized = _normalize_newlines(text, newline)
        if line_number == 1:
            if current:
                insertion = normalized if normalized.endswith(( "\r", "\n")) else normalized + newline
            else:
                insertion = normalized
            offset = 0
        elif line_number <= len(spans):
            offset = spans[line_number - 1][0]
            insertion = normalized if normalized.endswith(("\r", "\n")) else normalized + newline
        else:
            offset = len(current)
            insertion = (newline if current and not current.endswith(("\r", "\n")) else "") + normalized
        new_text = current[:offset] + insertion + current[offset:]
        transform_result = {
            "affected_range": {"start": offset, "end": offset + len(insertion), "inclusive": False},
            "line_number": line_number,
        }
        setattr(transform, "_result", transform_result)
        return new_text

    def wrapper(current, newline):
        result = transform(current, newline)
        if isinstance(result, dict):
            return result
        setattr(wrapper, "_result", getattr(transform, "_result", None))
        return result

    result = _edit_text_locked(path, "insert_text_at_line", wrapper)
    if result.get("ok"):
        result.update(getattr(wrapper, "_result", {}) or {})
    return result


def insert_text_at_offset(path: str = "", text: str = "", offset: Optional[int] = None,
                          confirmed: bool = False):
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return {"ok": False, "status": "failed", "operation": "insert_text_at_offset",
                "error": "offset must be a non-negative character offset",
                "error_code": "invalid_offset"}
    if not isinstance(text, str):
        return {"ok": False, "status": "failed", "operation": "insert_text_at_offset",
                "error": "text must be text", "error_code": "invalid_text"}

    def transform(current, newline):
        if offset > len(current):
            return {
                "_control": True,
                "ok": False,
                "status": "failed",
                "error": "offset exceeds the character count",
                "error_code": "offset_out_of_range",
                "character_count": len(current),
                "affected_range": {"start": None, "end": None},
            }
        normalized = _normalize_newlines(text, newline)
        new_text = current[:offset] + normalized + current[offset:]
        setattr(transform, "_result", {
            "affected_range": {"start": offset, "end": offset + len(normalized), "inclusive": False},
            "offset": offset,
        })
        return new_text

    def wrapper(current, newline):
        result = transform(current, newline)
        if isinstance(result, dict):
            return result
        setattr(wrapper, "_result", getattr(transform, "_result", None))
        return result

    result = _edit_text_locked(path, "insert_text_at_offset", wrapper)
    if result.get("ok"):
        result.update(getattr(wrapper, "_result", {}) or {})
    return result


def replace_text_range(path: str = "", start_line: Optional[int] = None,
                       end_line: Optional[int] = None, replacement_text: str = "",
                       confirmed: bool = False):
    if (isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1
            or isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < 1):
        return {"ok": False, "status": "failed", "operation": "replace_text_range",
                "error": "start_line and end_line must be positive 1-based integers",
                "error_code": "invalid_line_range"}
    if start_line > end_line:
        return {"ok": False, "status": "failed", "operation": "replace_text_range",
                "error": "start_line must not exceed end_line",
                "error_code": "invalid_line_range"}
    if not isinstance(replacement_text, str):
        return {"ok": False, "status": "failed", "operation": "replace_text_range",
                "error": "replacement_text must be text", "error_code": "invalid_replacement_text"}

    def transform(current, newline):
        spans = _line_spans(current)
        line_count = len(spans)
        if end_line > line_count:
            return {
                "_control": True,
                "ok": False,
                "status": "failed",
                "error": "Line range exceeds file boundaries",
                "error_code": "line_range_out_of_range",
                "line_count": line_count,
                "affected_range": {"start": None, "end": None},
            }
        start = spans[start_line - 1][0]
        end = spans[end_line - 1][2]
        normalized = _normalize_newlines(replacement_text, newline)
        if end_line < line_count and normalized and not normalized.endswith(("\r", "\n")):
            normalized += newline
        new_text = current[:start] + normalized + current[end:]
        setattr(transform, "_result", {
            "affected_range": {"start": start, "end": end, "inclusive": True,
                               "start_line": start_line, "end_line": end_line},
            "start_line": start_line,
            "end_line": end_line,
        })
        return new_text

    def wrapper(current, newline):
        result = transform(current, newline)
        if isinstance(result, dict):
            return result
        setattr(wrapper, "_result", getattr(transform, "_result", None))
        return result

    result = _edit_text_locked(path, "replace_text_range", wrapper)
    if result.get("ok"):
        result.update(getattr(wrapper, "_result", {}) or {})
    return result

