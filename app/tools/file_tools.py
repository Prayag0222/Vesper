"""Compatibility facade for filesystem tools.

New imports should use app.tools.filesystem responsibility modules.
Existing imports from app.tools.file_tools remain supported.
"""

import os
import shutil
import tempfile
import threading

from app.tools.base import ToolSpec
from app.tools.filesystem.file_operations import (
    read_clipboard, normalize_drive_path, get_desktop_path, _get_shell_folder,
    _safe_user_roots, list_folder, search_files, read_file, write_file,
    create_directory, create_file, inspect_file, extract_pdf_text,
)
from app.tools.filesystem.editing import (
    replace_text, insert_text_at_line, insert_text_at_offset, replace_text_range,
)
from app.tools.filesystem.copy_move import (
    copy_file, copy_directory, move_directory, move_file, rename_file,
    _sha256_and_size, _copy_destination_path, _directory_inventory,
    _directory_trees_match, _directory_move_same_volume,
)
from app.tools.filesystem.deletion import (
    delete_file, delete_directory,
)
from app.tools.filesystem.path_validation import (
    is_sensitive_path as _is_sensitive_path,
    is_blocked as _is_blocked,
    validate_windows_path as _validate_windows_path,
    is_reparse_or_symlink as _is_reparse_or_symlink,
    path_chain_has_reparse as _path_chain_has_reparse,
    protected_delete_target as _protected_delete_target,
)
from app.tools.filesystem.errors import classify_os_error as _classify_os_error
from app.tools.filesystem.locking import (
    acquire_file_lock as _acquire_file_lock,
    canonical_lock_path as _canonical_lock_path,
    get_lock_timeout as _get_lock_timeout,
)
from app.tools.filesystem.atomic_operations import (
    ATOMIC_WRITE_ERRORS as _ATOMIC_WRITE_ERRORS,
    calculate_file_hash as _calculate_file_hash,
    temporary_file_cleanup as _temporary_file_cleanup,
    safe_os_replace as _safe_os_replace,
    bounded_unlink as _bounded_unlink,
    bounded_rmdir as _bounded_rmdir,
    atomic_replace_locked as _atomic_replace_locked,
    atomic_write as _atomic_write,
)


def register_tools(target_registry) -> None:
    if target_registry.get("rename_file") is None:
        target_registry.register(ToolSpec(
            name="rename_file",
            description="Rename a file in place (or to an authorized target) with safety verification.",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "new_name": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False},
                },
                "required": ["source", "new_name"],
                "additionalProperties": False,
            },
            handler=lambda source, new_name, overwrite=False, confirmed=False: rename_file(
                source=source, new_name=new_name, overwrite=overwrite, confirmed=confirmed
            ),
            domain="filesystem",
            risk="normal",
            keywords=["rename", "file", "rename file"],
        ))
    if target_registry.get("move_file") is None:
        target_registry.register(ToolSpec(
            name="move_file",
            description="Move a file to a destination path or directory with verification.",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False},
                },
                "required": ["source", "destination"],
                "additionalProperties": False,
            },
            handler=lambda source, destination, overwrite=False, confirmed=False: move_file(
                source=source, destination=destination, overwrite=overwrite, confirmed=confirmed
            ),
            domain="filesystem",
            risk="normal",
            keywords=["move", "file", "move file"],
        ))
