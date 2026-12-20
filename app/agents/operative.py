"""Continuous Operative Agent — VESPER's autonomous desktop operative.

Watches filesystem and system events and *proposes* actions to the user
(never auto-executes destructive actions without explicit approval). Every
proposed action flows through ProactiveService → event bus → tray/GUI, where
the user can approve or reject. Execution goes through the shared
ToolOrchestrator + PermissionManager pipeline.

Design rules (from master plan §8 / safety guardrails):
  * Propose, never execute autonomously — destructive actions require user
    confirmation bound to exact arguments.
  * Fail-closed: any watcher failure is logged and the operative keeps running.
  * Bounded: watchers poll at a fixed interval; no unbounded recursion or
    resource growth.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.core.events import Event, EventType, event_bus
from app.memory.database import get_connection
from app.proactive.service import ProactiveService, validate_user_consent_message

logger = logging.getLogger(__name__)


@dataclass
class WatchRule:
    """A single filesystem watch rule."""

    id: str
    path: str  # directory to watch
    pattern: str = "*"  # glob pattern matched against new/changed file names
    recursive: bool = False
    event_kinds: tuple[str, ...] = ("created", "modified")  # what to react to
    cooldown_seconds: float = 60.0  # don't re-propose same file too often
    enabled: bool = True


@dataclass
class PendingProposal:
    """A proposal awaiting user approval."""

    proposal_id: str
    rule_id: str
    file_path: str
    event_kind: str
    suggested_action: str  # human-readable description
    tool_name: str  # tool to execute if approved
    tool_arguments: dict  # exact arguments for the tool
    created_at: str
    expires_at: float
    confirmed: bool = False


class OperativeAgent:
    """Continuous operative: watches events, proposes actions, never auto-executes."""

    def __init__(
        self,
        *,
        watch_dirs: Optional[list[str]] = None,
        poll_interval_seconds: float = 10.0,
        proactive_service: Optional[ProactiveService] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.poll_interval_seconds = max(5.0, float(poll_interval_seconds))
        self.proactive_service = proactive_service or ProactiveService(
            orchestrator=None, consent_validator=validate_user_consent_message
        )
        self._rules: dict[str, WatchRule] = {}
        self._rules_lock = threading.RLock()
        self._pending: dict[str, PendingProposal] = {}
        self._pending_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._file_states: dict[str, dict[str, tuple[float, int]]] = {}  # rule_id -> {path: (mtime, size)}
        self._file_states_lock = threading.RLock()

        # Default watch: the user's Documents and Desktop folders (bounded).
        default_dirs = watch_dirs or []
        for d in default_dirs:
            self.add_rule(
                WatchRule(
                    id=f"watch_{len(self._rules) + 1}",
                    path=d,
                    pattern="*",
                    recursive=False,
                    event_kinds=("created", "modified"),
                )
            )

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self.enabled:
            logger.info("OperativeAgent disabled; not starting.")
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="VESPER-Operative", daemon=True
        )
        self._thread.start()
        logger.info("OperativeAgent started.")

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("OperativeAgent did not stop")

    # -- watch rules ----------------------------------------------------------

    def add_rule(self, rule: WatchRule) -> None:
        with self._rules_lock:
            self._rules[rule.id] = rule

    def remove_rule(self, rule_id: str) -> bool:
        with self._rules_lock:
            return self._rules.pop(rule_id, None) is not None

    def list_rules(self) -> list[WatchRule]:
        with self._rules_lock:
            return list(self._rules.values())

    def enable_rule(self, rule_id: str, enabled: bool = True) -> bool:
        with self._rules_lock:
            rule = self._rules.get(rule_id)
            if rule is None:
                return False
            # WatchRule is frozen; replace with updated copy.
            self._rules[rule_id] = WatchRule(
                id=rule.id,
                path=rule.path,
                pattern=rule.pattern,
                recursive=rule.recursive,
                event_kinds=rule.event_kinds,
                cooldown_seconds=rule.cooldown_seconds,
                enabled=enabled,
            )
            return True

    # -- pending proposals ----------------------------------------------------

    def list_pending(self) -> list[PendingProposal]:
        with self._pending_lock:
            now = time.time()
            return [p for p in self._pending.values() if p.expires_at > now]

    def confirm_proposal(self, proposal_id: str) -> dict:
        """Approve a pending proposal. Executes the action via the shared pipeline.

        The actual tool execution is deferred to the caller (main.py) which
        wires it through ToolOrchestrator. Here we mark the proposal confirmed
        and return the tool call for the host to execute.
        """
        with self._pending_lock:
            proposal = self._pending.pop(proposal_id, None)
        if proposal is None:
            return {"ok": False, "status": "not_found", "reason": "Proposal not found or expired"}
        if time.time() > proposal.expires_at:
            return {"ok": False, "status": "expired", "reason": "Proposal has expired"}

        proposal.confirmed = True
        return {
            "ok": True,
            "status": "approved",
            "proposal_id": proposal.proposal_id,
            "tool_name": proposal.tool_name,
            "tool_arguments": proposal.tool_arguments,
            "message": (
                f"Approved, Sir. I'll {proposal.suggested_action}. "
                f"This will execute through the normal authorization pipeline."
            ),
        }

    def reject_proposal(self, proposal_id: str) -> dict:
        with self._pending_lock:
            proposal = self._pending.pop(proposal_id, None)
        if proposal is None:
            return {"ok": False, "status": "not_found", "reason": "Proposal not found or expired"}
        return {
            "ok": True,
            "status": "rejected",
            "message": f"Action cancelled, Sir. {proposal.suggested_action} will not be performed.",
        }

    # -- main loop ------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception("OperativeAgent tick failed")
            self._stop.wait(self.poll_interval_seconds)

    def _tick(self) -> None:
        now = time.time()
        with self._rules_lock:
            rules = [r for r in self._rules.values() if r.enabled]

        for rule in rules:
            try:
                self._check_rule(rule, now)
            except Exception:
                logger.exception("OperativeAgent rule %s check failed", rule.id)

        # Expire old proposals.
        with self._pending_lock:
            expired = [pid for pid, p in self._pending.items() if p.expires_at <= now]
            for pid in expired:
                self._pending.pop(pid, None)

    @staticmethod
    def _is_ignored_file(path: Path) -> bool:
        name = path.name.lower()
        return (
            name in {"desktop.ini", "thumbs.db", ".ds_store"}
            or name.startswith("~$")
            or name.endswith(".tmp")
        )

    def _check_rule(self, rule: WatchRule, now: float) -> None:
        root = Path(rule.path)
        if not root.is_dir():
            return

        # Build the current set of matching files.
        try:
            if rule.recursive:
                files = [p for p in root.rglob(rule.pattern) if p.is_file() and not self._is_ignored_file(p)]
            else:
                files = [p for p in root.glob(rule.pattern) if p.is_file() and not self._is_ignored_file(p)]
        except (OSError, PermissionError):
            return

        with self._file_states_lock:
            has_baseline = rule.id in self._file_states
            previous = dict(self._file_states.get(rule.id, {}))
            current: dict[str, tuple[float, int]] = {}

        for path in files:
            try:
                stat = path.stat()
                key = str(path.resolve())
                current[key] = (stat.st_mtime, stat.st_size)
            except (OSError, PermissionError):
                continue

            if not has_baseline:
                continue

            mtime_size = current[key]
            prev = previous.get(key)
            is_new = prev is None
            is_modified = prev is not None and mtime_size != prev

            if is_new and "created" in rule.event_kinds:
                self._propose(rule, key, "created")
            elif is_modified and "modified" in rule.event_kinds:
                # Cooldown: don't re-propose the same modified file too soon.
                proposal = self._find_recent_proposal(key, "modified")
                if proposal is None:
                    self._propose(rule, key, "modified")

        with self._file_states_lock:
            self._file_states[rule.id] = current

    def _propose(self, rule: WatchRule, file_path: str, event_kind: str) -> None:
        """Create a pending proposal for a file event.

        Requires host consent: we store the proposal and publish a
        PROACTIVE_SUGGESTION event so the tray/GUI can ask the user.
        """
        file_name = Path(file_path).name

        # Determine a sensible suggested action based on file type.
        ext = Path(file_path).suffix.lower()
        if ext in {".py", ".js", ".ts", ".txt", ".md", ".json", ".csv", ".log"}:
            tool_name = "read_file"
            tool_arguments = {"path": file_path, "max_chars": 5000}
            suggested = f"read the new file '{file_name}'"
        elif ext in {".png", ".jpg", ".jpeg", ".pdf"}:
            tool_name = "inspect_file"
            tool_arguments = {"path": file_path}
            suggested = f"inspect the new file '{file_name}'"
        else:
            tool_name = "get_system_status"
            tool_arguments = {}
            suggested = f"note the new file '{file_name}'"

        proposal_id = hashlib.sha256(
            f"{rule.id}:{file_path}:{event_kind}:{time.time()}".encode()
        ).hexdigest()[:16]

        proposal = PendingProposal(
            proposal_id=proposal_id,
            rule_id=rule.id,
            file_path=file_path,
            event_kind=event_kind,
            suggested_action=suggested,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            created_at=datetime.now(timezone.utc).isoformat(),
            expires_at=time.time() + 300,  # 5 minutes
        )

        with self._pending_lock:
            self._pending[proposal_id] = proposal

        # Publish a proactive suggestion so the UI can ask the user.
        event = Event(
            type=EventType.PROACTIVE_SUGGESTION,
            data={
                "source": "operative_agent",
                "proposal_id": proposal_id,
                "rule_id": rule.id,
                "file_path": file_path,
                "event_kind": event_kind,
                "suggested_action": suggested,
                "tool_name": tool_name,
                "tool_arguments": tool_arguments,
                "requires_user_approval": True,
                "expires_in_seconds": int(proposal.expires_at - time.time()),
            },
            source="OperativeAgent",
        )
        event_bus.publish(event)
        logger.info(
            "OperativeAgent proposed %s for %s (proposal %s)",
            suggested, file_path, proposal_id,
        )

    def _find_recent_proposal(self, file_path: str, event_kind: str) -> Optional[PendingProposal]:
        with self._pending_lock:
            for p in self._pending.values():
                if p.file_path == file_path and p.event_kind == event_kind:
                    return p
        return None


# Module-level default
_default_operative: Optional[OperativeAgent] = None


def default_operative(
    *,
    watch_dirs: Optional[list[str]] = None,
    poll_interval_seconds: float = 10.0,
    proactive_service: Optional[ProactiveService] = None,
    enabled: bool = True,
) -> OperativeAgent:
    global _default_operative
    if _default_operative is None:
        _default_operative = OperativeAgent(
            watch_dirs=watch_dirs,
            poll_interval_seconds=poll_interval_seconds,
            proactive_service=proactive_service,
            enabled=enabled,
        )
    return _default_operative
