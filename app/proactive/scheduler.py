"""Lightweight host-managed scheduler for recurring and scheduled agent tasks.

VESPER's autonomous agent core needs two things beyond on-demand planning:
  1. Cron-like recurring schedules (e.g., "every morning at 8:00", "every hour").
  2. A persistent daemon/operative that watches filesystem/system events and
     proposes (never executes without approval) actions.

This module provides the scheduler; the daemon lives in
``app/agents/operative.py``. All schedules are host-approved and every
dispatched task runs through the shared ToolOrchestrator + PermissionManager
pipeline, so nothing executes without authorization.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MAX_TIMER_DELAY_SECONDS = 3_600_000.0


@dataclass(frozen=True)
class ScheduledTask:
    """A single scheduled task definition."""

    id: str
    name: str
    description: str
    # cron-like spec: "every N seconds/minutes/hours" or a fixed ISO due time
    schedule: str
    agent_id: str
    objective: str
    enabled: bool = True
    last_run_at: Optional[str] = None
    next_run_at: Optional[str] = None
    run_count: int = 0


class Scheduler:
    """Polls due scheduled tasks and dispatches them through an agent hub.

    Parameters
    ----------
    agent_hub:
        The :class:`app.agents.agent.AgentHub` used to delegate tasks to
        registered agents.
    interval_seconds:
        Polling interval (minimum 5 s).
    """

    def __init__(self, agent_hub, *, interval_seconds: float = 30.0):
        self.agent_hub = agent_hub
        self.interval_seconds = max(5.0, float(interval_seconds))
        self._tasks: Dict[str, ScheduledTask] = {}
        self._task_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="VESPER-Scheduler", daemon=True
        )
        self._thread.start()

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("Scheduler did not stop")

    # -- task management -------------------------------------------------

    def add_task(self, task: ScheduledTask) -> None:
        with self._task_lock:
            self._tasks[str(task.id)] = task

    def remove_task(self, task_id: str) -> bool:
        with self._task_lock:
            return self._tasks.pop(str(task_id), None) is not None

    def enable_task(self, task_id: str, enabled: bool = True) -> bool:
        with self._task_lock:
            task = self._tasks.get(str(task_id))
            if task is None:
                return False
            object.__setattr__(task, "enabled", enabled)
            return True

    def list_tasks(self) -> List[ScheduledTask]:
        with self._task_lock:
            return list(self._tasks.values())

    # -- polling loop ----------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception("Scheduler tick failed")
            self._stop.wait(self.interval_seconds)

    def _tick(self) -> None:
        now = datetime.now(timezone.utc)
        due: List[ScheduledTask] = []
        with self._task_lock:
            for task in self._tasks.values():
                if not task.enabled:
                    continue
                if self._is_due(task, now):
                    due.append(task)
        for task in due:
            self._dispatch(task)

    def _is_due(self, task: ScheduledTask, now: datetime) -> bool:
        """Return True if the task should run now based on its schedule spec."""
        spec = str(task.schedule or "").strip().lower()
        if not spec:
            return False

        # Fixed one-shot time: run at/before now, once.
        if spec.startswith("at ") or "T" in spec:
            try:
                due = _parse_iso(spec.replace("at ", "", 1))
            except ValueError:
                return False
            if task.last_run_at is not None:
                return False  # one-shot already ran
            return due <= now

        # Recurring: "every N seconds/minutes/hours"
        parts = spec.split()
        if len(parts) == 3 and parts[0] == "every":
            try:
                n = int(parts[1])
            except ValueError:
                return False
            unit = parts[2]
            if unit in {"second", "seconds"}:
                delta = timedelta(seconds=n)
            elif unit in {"minute", "minutes"}:
                delta = timedelta(minutes=n)
            elif unit in {"hour", "hours"}:
                delta = timedelta(hours=n)
            else:
                return False
            last = task.last_run_at
            if last is None:
                return True  # first run immediately
            try:
                last_dt = _parse_iso(last)
            except ValueError:
                return True
            return now - last_dt >= delta

        return False

    def _dispatch(self, task: ScheduledTask) -> None:
        now = datetime.now(timezone.utc).isoformat()
        try:
            result = self.agent_hub.delegate_task(
                recipient_id=task.agent_id,
                objective=task.objective,
                sender_id="scheduler",
                context=f"Scheduled task '{task.name}' ({task.id}) triggered at {now}.",
            )
            if isinstance(result, dict):
                status_val = str(result.get("status", "failed") or "failed")
                ok = bool(result.get("ok", status_val == "completed"))
                detail = str(result.get("detail", "") or "")
            else:
                ok = bool(result.ok)
                detail = result.detail or ""
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Scheduled task %s failed", task.id)
            ok = False
            detail = f"Task dispatch error: {type(exc).__name__}"
        finally:
            with self._task_lock:
                current = self._tasks.get(str(task.id))
                if current is None:
                    return
                object.__setattr__(current, "last_run_at", now)
                object.__setattr__(current, "run_count", current.run_count + 1)
                # One-shot tasks disable themselves after running.
                if spec_is_one_shot(current.schedule):
                    object.__setattr__(current, "enabled", False)
        logger.info(
            "Scheduled task %s (%s) dispatched: ok=%s detail=%s",
            task.id, task.name, ok, detail[:120],
        )


def spec_is_one_shot(schedule: str) -> bool:
    spec = str(schedule or "").strip().lower()
    return spec.startswith("at ") or ("T" in spec and not spec.startswith("every"))


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
