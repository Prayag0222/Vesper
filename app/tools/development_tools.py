"""Host-bounded development process execution; never invokes a shell."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


def _root():
    configured = os.environ.get("VESPER_DEVELOPMENT_ROOT", "").strip()
    return Path(configured).expanduser().resolve() if configured else None


def _commands():
    return {item.strip().lower() for item in
            os.environ.get("VESPER_ALLOWED_DEV_COMMANDS", "").split(",") if item.strip()}


def is_configured():
    root = _root()
    return bool(root and root.is_dir() and _commands())


def _drain(stream, buffer: bytearray):
    while True:
        chunk = stream.read(4096)
        if not chunk:
            return
        buffer.extend(chunk)
        if len(buffer) > 12000:
            del buffer[:-12000]


def run_command(command: str, arguments=None, relative_cwd: str = ".",
                timeout_seconds: int = 30, *, cancellation_event=None):
    allowed = _commands()
    root = _root()
    name = Path(str(command or "")).name.lower()
    if not root or not root.is_dir() or not allowed:
        return {"ok": False, "error": "Development execution is not enabled by host configuration"}
    if not name or name not in allowed:
        return {"ok": False, "error": "Command is not in the host allowlist"}
    if name in {"cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
                "bash", "sh", "zsh", "wscript", "cscript", "cscript.exe"}:
        return {"ok": False, "error": "Shell and script-host commands are not allowed"}
    arguments = [] if arguments is None else arguments
    if not isinstance(arguments, list) or len(arguments) > 32 or any(
        not isinstance(arg, str) or len(arg) > 2048 or "\x00" in arg for arg in arguments
    ):
        return {"ok": False, "error": "Invalid bounded command arguments"}
    try:
        cwd = (root / str(relative_cwd or ".")).resolve()
        if not cwd.is_relative_to(root) or not cwd.is_dir():
            return {"ok": False, "error": "Working directory must be inside the configured workspace"}
    except (OSError, ValueError):
        return {"ok": False, "error": "Invalid working directory"}
    try:
        timeout_seconds = max(1, min(int(timeout_seconds), 60))
    except (ValueError, TypeError):
        timeout_seconds = 30
    executable = shutil.which(name)
    if not executable:
        return {"ok": False, "error": "Allowlisted command is unavailable on PATH"}
    env_keys = ("PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "PATHEXT")
    safe_env = {key: os.environ[key] for key in env_keys if key in os.environ}
    try:
        process = subprocess.Popen(
            [executable, *arguments], cwd=str(cwd), env=safe_env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            shell=False, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except OSError as exc:
        return {"ok": False, "error": f"Command could not start ({type(exc).__name__})"}
    stdout_tail, stderr_tail = bytearray(), bytearray()
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout_tail), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, stderr_tail), daemon=True),
    ]
    for reader in readers:
        reader.start()

    def finish():
        for reader in readers:
            reader.join(timeout=1)
        return stdout_tail.decode("utf-8", errors="replace"), stderr_tail.decode("utf-8", errors="replace")

    deadline = time.monotonic() + timeout_seconds
    try:
        while process.poll() is None:
            if cancellation_event and cancellation_event.is_set():
                process.kill()
                process.wait(timeout=2)
                finish()
                return {"ok": False, "status": "cancelled", "error": "Command cancelled"}
            if time.monotonic() >= deadline:
                process.kill()
                process.wait(timeout=2)
                out, err = finish()
                return {"ok": False, "status": "timeout", "stdout": out[-12000:],
                        "stderr": err[-12000:], "error": "Command timed out"}
            time.sleep(0.05)
        out, err = finish()
        return {"ok": process.returncode == 0, "return_code": process.returncode,
                "stdout": out[-12000:], "stderr": err[-12000:],
                "workspace": str(cwd.relative_to(root))}
    except Exception as exc:
        try:
            process.kill()
        except OSError:
            pass
        return {"ok": False, "error": f"Command execution failed ({type(exc).__name__})"}


def codeact_python(
    code: str,
    relative_cwd: str = ".",
    timeout_seconds: int = 10,
    *,
    cancellation_event=None,
):
    """Execute bounded Python code in isolated mode (``python -I``) inside workspace."""

    source = str(code or "")
    if not source.strip() or len(source) > 16000:
        return {"ok": False, "error": "Python code must be non-empty and at most 16000 chars"}

    root = _root() or Path(os.getcwd()).resolve()
    try:
        cwd = (root / str(relative_cwd or ".")).resolve()
        if not cwd.is_relative_to(root) or not cwd.is_dir():
            return {"ok": False, "error": "Working directory must be inside the workspace"}
    except (OSError, ValueError):
        return {"ok": False, "error": "Invalid working directory"}

    try:
        timeout_seconds = max(1, min(int(timeout_seconds), 30))
    except (ValueError, TypeError):
        timeout_seconds = 10

    env_keys = ("PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "PATHEXT")
    safe_env = {key: os.environ[key] for key in env_keys if key in os.environ}

    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", source],
            cwd=str(cwd),
            env=safe_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except OSError as exc:
        return {"ok": False, "error": f"CodeAct Python could not start ({type(exc).__name__})"}

    stdout_tail, stderr_tail = bytearray(), bytearray()
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout_tail), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, stderr_tail), daemon=True),
    ]
    for reader in readers:
        reader.start()

    def finish():
        for reader in readers:
            reader.join(timeout=1)
        return (
            stdout_tail.decode("utf-8", errors="replace")[-12000:],
            stderr_tail.decode("utf-8", errors="replace")[-12000:],
        )

    deadline = time.monotonic() + timeout_seconds
    try:
        while process.poll() is None:
            if cancellation_event and cancellation_event.is_set():
                process.kill()
                process.wait(timeout=2)
                finish()
                return {"ok": False, "status": "cancelled", "error": "CodeAct execution cancelled"}
            if time.monotonic() >= deadline:
                process.kill()
                process.wait(timeout=2)
                out, err = finish()
                return {
                    "ok": False,
                    "status": "timeout",
                    "stdout": out,
                    "stderr": err,
                    "error": "CodeAct execution timed out",
                }
            time.sleep(0.03)
        out, err = finish()
        return {
            "ok": process.returncode == 0,
            "return_code": process.returncode,
            "stdout": out,
            "stderr": err,
            "workspace": str(cwd.relative_to(root)),
        }
    except Exception as exc:
        try:
            process.kill()
        except OSError:
            pass
        return {"ok": False, "error": f"CodeAct execution failed ({type(exc).__name__})"}
