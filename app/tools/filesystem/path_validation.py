import os
from pathlib import Path, PureWindowsPath
from typing import Optional


SYSTEM_DIR_NAMES = {
    "windows", "program files", "program files (x86)", "programdata",
    "$recycle.bin", "system volume information",
}
CREDENTIAL_MARKERS = {".ssh", ".aws", ".azure", ".gnupg", "credentials", "secrets"}
SENSITIVE_FILENAMES = {
    ".env", ".npmrc", ".pypirc", ".netrc", ".git-credentials",
    "id_rsa", "id_ed25519", "id_ecdsa", "credentials.json", "secrets.json",
}
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
WINDOWS_INVALID_CHARS = set('<>:"|?*')


def normalize_drive_path(path: str = ""):
    if isinstance(path, os.PathLike):
        raw = os.fspath(path)
    elif isinstance(path, str):
        raw = path
    else:
        return path
    value = str(raw or "").strip()
    if not value:
        return value
    aliases = {
        "d drive": "D:\\",
        "day drive": "D:\\",
        "dee drive": "D:\\",
        "c drive": "C:\\",
        "see drive": "C:\\",
    }
    lowered = value.lower()
    if lowered in aliases:
        return aliases[lowered]
    for prefix, drive_root in (
        ("d drive ", "D:\\"),
        ("day drive ", "D:\\"),
        ("dee drive ", "D:\\"),
        ("c drive ", "C:\\"),
        ("see drive ", "C:\\"),
    ):
        if lowered.startswith(prefix):
            rest = value[len(prefix):].lstrip("\\/ ")
            return drive_root + rest
    if len(value) >= 2 and value[0].isalpha() and value[1] == ":":
        if len(value) == 2:
            return f"{value[0].upper()}:\\"
        if value[2] not in ("\\", "/"):
            return f"{value[0].upper()}:\\{value[2:]}"
    return value


def _normalized_path(path) -> Path:
    text = normalize_drive_path(str(path))
    return Path(text)


def is_sensitive_path(path: Path) -> bool:
    name = path.name.lower()
    if name in SENSITIVE_FILENAMES:
        return True
    if name.startswith(".env.") and not name.endswith((".example", ".sample", ".template")):
        return True
    return path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}


def validate_windows_path(value: str) -> Optional[str]:
    if os.name != "nt":
        return None
    if not value or "\x00" in value or len(value) > 32767:
        return "invalid_path"
    value = normalize_drive_path(value)
    try:
        parsed = PureWindowsPath(value)
        components = [
            part for part in parsed.parts
            if part and part != parsed.anchor and part not in ("\\", "/")
        ]
    except Exception:
        return "invalid_path"
    for component in components:
        name = component.rstrip(" .")
        if not name or len(name) > 255 or component != name:
            return "invalid_path"
        if any(ord(char) < 32 or char in WINDOWS_INVALID_CHARS for char in component):
            return "invalid_path"
        if name.split(".", 1)[0].upper() in WINDOWS_RESERVED_NAMES:
            return "invalid_path"
    return None


def is_reparse_or_symlink(path: Path) -> bool:
    path = _normalized_path(path)
    try:
        mode = path.lstat().st_mode
        if hasattr(os.path, "isjunction") and os.path.isjunction(str(path)):
            return True
        if mode & getattr(os, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            return True
        return path.is_symlink()
    except (FileNotFoundError, OSError):
        return False


def path_chain_has_reparse(path: Path) -> bool:
    path = _normalized_path(path)
    try:
        parts = path.parts
        current = Path(parts[0]) if parts else path
        for index in range(1, len(parts)):
            current = Path(*parts[:index + 1])
            if current.exists() or current.is_symlink():
                if is_reparse_or_symlink(current):
                    return True
    except (OSError, RuntimeError):
        return True
    return False


def is_blocked(path: Path) -> bool:
    path = _normalized_path(path)
    if validate_windows_path(str(path)):
        return True
    resolved = Path(os.path.abspath(str(path))).resolve()
    parts = {str(part).lower() for part in resolved.parts}
    if parts & SYSTEM_DIR_NAMES or parts & CREDENTIAL_MARKERS:
        return True
    for root in (
        Path("C:/Windows"),
        Path("C:/Program Files"),
        Path("C:/Program Files (x86)"),
        Path("C:/ProgramData"),
    ):
        try:
            resolved.relative_to(root.resolve())
            return True
        except Exception:
            pass
    return False


def protected_delete_target(target: Path) -> bool:
    target = _normalized_path(target)
    if is_blocked(target):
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
