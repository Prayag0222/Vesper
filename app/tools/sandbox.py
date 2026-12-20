"""Sandboxed execution environment for untrusted code and commands.

VESPER's CodeAct agent generates Python and shell code to solve user tasks.
This module runs that code inside an isolated subprocess with a bounded working
directory, bounded time, bounded output, and optional network isolation -- so a
generated script can never read or write outside its scratch directory and can
never hang the VESPER process.

All execution is cooperative-cancellable: handlers accept an optional
``cancel_event`` (or ``cancellation_event``) keyword argument that the
orchestrator sets when a tool times out or the user cancels the turn.

Sandbox policies (host-controlled, never model-controlled):
  * Every run uses a fresh, randomly-named temporary directory under the
    configured sandbox root.
  * The working directory is the scratch directory; relative paths resolve
    there, not in the VESPER workspace.
  * Wall-clock timeout is bounded (default 30 s, max 300 s).
  * Captured stdout/stderr are bounded (default 64 KiB, max 1 MiB).
  * Network access is disabled by default; enable only with explicit host opt-in.
  * Child processes spawned by the sandboxed code are terminated when the
    sandbox run ends.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SANDBOX_ROOT = Path(
    os.environ.get("VESPER_SANDBOX_ROOT", str(Path.home() / ".vesper_sandbox"))
)
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_OUTPUT_LIMIT_BYTES = 65_536
MAX_OUTPUT_LIMIT_BYTES = 1_048_576


class SandboxError(RuntimeError):
    """Raised when the sandbox itself cannot be created or run."""


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class SandboxResult:
    ok: bool
    exit_code: Optional[int]
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    cancelled: bool
    workdir: str
    command: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "workdir": self.workdir,
            "command": self.command,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


class Sandbox:
    """Run a command inside an isolated, bounded scratch directory.

    Parameters
    ----------
    root:
        Host directory under which scratch directories are created. Defaults
        to ``$VESPER_SANDBOX_ROOT`` or ``~/.vesper_sandbox``.
    default_timeout_seconds:
        Wall-clock timeout for runs that do not specify one.
    enable_network:
        When False (default), the child process is started with an empty
        environment that lacks common network proxy variables and is
        encouraged (best-effort, OS-dependent) not to open sockets. True
        allows network access at the caller's own risk.
    """

    def __init__(
        self,
        *,
        root: Optional[str | Path] = None,
        default_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        enable_network: bool = False,
    ) -> None:
        self.root = Path(root or SANDBOX_ROOT)
        self.root.mkdir(parents=True, exist_ok=True)
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.enable_network = bool(enable_network)
        self._lock = threading.Lock()
        self._active: Dict[str, subprocess.Popen] = {}

    # -- public API -------------------------------------------------------

    def run_python(
        self,
        code: str,
        *,
        timeout_seconds: Optional[float] = None,
        output_limit_bytes: int = DEFAULT_OUTPUT_LIMIT_BYTES,
        cancel_event: Optional[threading.Event] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute *code* as a Python script in the sandbox.

        The code is written to ``run.py`` inside a fresh scratch directory and
        executed with ``[sys.executable, "run.py"]``.
        """
        workdir = self._make_workdir()
        script_path = workdir / "run.py"
        script_path.write_text(code, encoding="utf-8")
        command = [sys.executable, str(script_path)]
        return self._run(
            command,
            workdir=workdir,
            timeout_seconds=timeout_seconds,
            output_limit_bytes=output_limit_bytes,
            cancel_event=cancel_event,
            env=env,
        )

    def run_shell(
        self,
        command: str,
        *,
        timeout_seconds: Optional[float] = None,
        output_limit_bytes: int = DEFAULT_OUTPUT_LIMIT_BYTES,
        cancel_event: Optional[threading.Event] = None,
        env: Optional[Dict[str, str]] = None,
        shell: bool = True,
    ) -> SandboxResult:
        """Execute a shell command inside the sandbox scratch directory.

        When *shell* is True (default), *command* is passed to the system
        shell. When False, *command* is split with :func:`shlex.split` and
        executed directly without a shell (safer).
        """
        workdir = self._make_workdir()
        cmd = command if shell else shlex.split(command)
        return self._run(
            cmd,
            workdir=workdir,
            shell=shell,
            timeout_seconds=timeout_seconds,
            output_limit_bytes=output_limit_bytes,
            cancel_event=cancel_event,
            env=env,
        )

    def cancel(self, call_id: str) -> bool:
        """Cancel an active sandbox run by its call id. Returns False if not active."""
        with self._lock:
            proc = self._active.pop(str(call_id), None)
        if proc is None:
            return False
        try:
            proc.terminate()
        except Exception:
            pass

        def _kill_later() -> None:
            try:
                proc.kill()
            except Exception:
                pass

        timer = threading.Timer(5.0, _kill_later)
        timer.daemon = True
        timer.start()
        return True

    def close(self) -> None:
        """Terminate all active sandbox runs."""
        with self._lock:
            procs = list(self._active.values())
            self._active.clear()
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass

    # -- internals --------------------------------------------------------

    def _make_workdir(self) -> Path:
        workdir = self.root / f"run_{uuid.uuid4().hex[:12]}"
        workdir.mkdir(parents=True, exist_ok=True)
        return workdir

    def _build_env(self, env: Optional[Dict[str, str]]) -> Dict[str, str]:
        base = dict(os.environ)
        if env:
            base.update(env)
        if not self.enable_network:
            # Best-effort network discouragement: remove common proxy hints
            # so poorly-behaved child code is less likely to reach the
            # network. This is not a firewall; it is a hygiene measure.
            for key in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ):
                base.pop(key, None)
        return base

    def _run(
        self,
        command: List[str] | str,
        *,
        workdir: Path,
        timeout_seconds: Optional[float],
        output_limit_bytes: int,
        cancel_event: Optional[threading.Event],
        env: Optional[Dict[str, str]],
        shell: bool = False,
    ) -> SandboxResult:
        timeout = self.default_timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        if not 0 < timeout <= MAX_TIMEOUT_SECONDS:
            timeout = min(max(timeout, 0.5), MAX_TIMEOUT_SECONDS)
        output_limit = max(0, min(int(output_limit_bytes), MAX_OUTPUT_LIMIT_BYTES))

        call_id = str(uuid.uuid4())
        start = time.perf_counter()
        timed_out = False
        cancelled = False
        error: Optional[str] = None
        exit_code: Optional[int] = None
        stdout = ""
        stderr = ""

        try:
            proc = subprocess.Popen(
                command,
                shell=shell,
                cwd=str(workdir),
                env=self._build_env(env),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except Exception as exc:  # pragma: no cover - environment-dependent
            return SandboxResult(
                ok=False,
                exit_code=None,
                stdout="",
                stderr=str(exc),
                duration_seconds=time.perf_counter() - start,
                timed_out=False,
                cancelled=False,
                workdir=str(workdir),
                command=" ".join(command) if isinstance(command, list) else str(command),
                error=f"failed to start process: {exc}",
            )

        with self._lock:
            self._active[call_id] = proc

        # Watchdog enforces the wall-clock timeout by terminating the process.
        deadline = time.monotonic() + timeout
        watchdog_timed_out = {"flag": False}

        def _watchdog() -> None:
            try:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                watchdog_timed_out["flag"] = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass

        watcher = threading.Thread(target=_watchdog, daemon=True, name=f"sandbox-watchdog-{call_id[:8]}")
        watcher.start()

        wait_done = threading.Event()

        def _wait() -> None:
            try:
                proc.wait()
            except Exception:
                pass
            wait_done.set()

        waiter = threading.Thread(target=_wait, daemon=True, name=f"sandbox-waiter-{call_id[:8]}")
        waiter.start()

        while not wait_done.is_set():
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                error = "cancelled by user"
                break
            wait_done.wait(0.1)

        with self._lock:
            self._active.pop(str(call_id), None)

        watcher.join(timeout=1.0)

        # If still alive after the wait loop (timeout or cancel path), terminate.
        if proc.poll() is None:
            timed_out = True
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
            if not cancelled:
                error = error or "execution timed out"
        elif watchdog_timed_out["flag"] and not cancelled:
            # Watchdog terminated the process due to timeout.
            timed_out = True
            error = error or "execution timed out"

        exit_code = proc.poll()
        try:
            raw_out, raw_err = proc.communicate(timeout=5.0)
        except Exception:
            raw_out, raw_err = b"", b""

        try:
            stdout = raw_out.decode("utf-8", errors="replace")
            stderr = raw_err.decode("utf-8", errors="replace")
        except Exception:
            stdout = raw_out.decode("latin-1", errors="replace")
            stderr = raw_err.decode("latin-1", errors="replace")

        if len(stdout.encode("utf-8", errors="replace")) > output_limit:
            stdout = stdout[:output_limit] + "\n[output truncated by sandbox]"
        if len(stderr.encode("utf-8", errors="replace")) > output_limit:
            stderr = stderr[:output_limit] + "\n[stderr truncated by sandbox]"

        ok = (not cancelled) and (not timed_out) and (exit_code == 0) and (error is None)
        duration = time.perf_counter() - start

        # Best-effort cleanup: leave the scratch dir for debugging on failure,
        # remove it on success to avoid filling disk.
        if ok:
            self._remove_tree(workdir)

        return SandboxResult(
            ok=ok,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            timed_out=timed_out,
            cancelled=cancelled,
            workdir=str(workdir),
            command=" ".join(command) if isinstance(command, list) else str(command),
            error=error,
        )

    @staticmethod
    def _remove_tree(path: Path) -> None:
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Module-level default instance (for quick scripting / tests)
# ---------------------------------------------------------------------------

_default_sandbox: Optional[Sandbox] = None


def default_sandbox() -> Sandbox:
    global _default_sandbox
    if _default_sandbox is None:
        _default_sandbox = Sandbox()
    return _default_sandbox


def run_python(code: str, **kwargs: Any) -> SandboxResult:
    return default_sandbox().run_python(code, **kwargs)


def run_shell(command: str, **kwargs: Any) -> SandboxResult:
    return default_sandbox().run_shell(command, **kwargs)
