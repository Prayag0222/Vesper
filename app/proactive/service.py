"""Evidence-based suggestions and explicitly consented proactive policies."""

import os
import threading
from datetime import datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.events import Event, EventType, event_bus
import app.memory.database as _database_module
from app.memory.database import get_connection
from app.planning.service import PlanningService

_MAX_TIMER_DELAY_SECONDS = 3_600_000.0  # Safe bound under Windows 49.7-day wait limit


def _ensure_alerts_table(connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS scheduled_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL CHECK(kind IN ('reminder', 'alarm')),
            title TEXT NOT NULL DEFAULT '',
            message TEXT NOT NULL,
            due_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'triggered', 'cancelled')),
            triggered_at TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_scheduled_alerts_status_due ON scheduled_alerts(status, due_at)"
    )


class ProactiveService:
    """Suggest next steps from approved plans; execute only authorized tools."""

    def __init__(self, *, planning=None, orchestrator=None, autonomous_allowlist=(),
                 consent_validator=None, event_bus_instance=event_bus, subscribe_events=False):
        self.planning = planning or PlanningService()
        self.orchestrator = orchestrator
        self.consent_validator = consent_validator
        self.event_bus = event_bus_instance
        self._timers: dict[int, threading.Timer] = {}
        self._timer_lock = threading.RLock()
        self._closed = False
        if autonomous_allowlist:
            raise ValueError("Autonomous tool execution is disabled")
        if subscribe_events:
            for event_type in EventType:
                if event_type != EventType.PROACTIVE_SUGGESTION:
                    self.event_bus.subscribe(event_type, self._on_event)
        try:
            if Path(_database_module.DATABASE_PATH).expanduser().is_file():
                self.reload_timers()
        except Exception:
            pass

    def create_policy(self, *, kind, title, message, consent_message_id,
                      due_at=None, event_type=None, cooldown_seconds=3600,
                      quiet_start=None, quiet_end=None, timezone_name="Asia/Kolkata"):
        """Persist an opt-in reminder/suggestion policy after host consent validation."""
        if self.consent_validator is None or not self.consent_validator(consent_message_id, kind):
            raise PermissionError("Host-validated user consent is required")
        if kind not in {"reminder", "event_suggestion"}:
            raise ValueError("Unsupported proactive policy kind")
        title, message = str(title).strip(), str(message).strip()
        if not title or len(title) > 160 or not message or len(message) > 500:
            raise ValueError("Policy title/message is empty or too long")
        if isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, int) or not 60 <= cooldown_seconds <= 2_592_000:
            raise ValueError("Policy cooldown must be between one minute and thirty days")
        if (quiet_start is None) != (quiet_end is None):
            raise ValueError("quiet_start and quiet_end must be supplied together")
        if quiet_start is not None:
            quiet_start = _parse_clock(quiet_start)
            quiet_end = _parse_clock(quiet_end)
        try:
            ZoneInfo(str(timezone_name))
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Policy timezone is not recognized")
        if kind == "reminder":
            parsed = _parse_time(due_at)
            event_name = None
            due_text = parsed.isoformat()
        else:
            try:
                event_name = EventType(event_type).value
            except (ValueError, TypeError):
                raise ValueError("Event suggestion requires a supported EventType")
            if event_name == EventType.PROACTIVE_SUGGESTION.value:
                raise ValueError("Proactive suggestions cannot recursively trigger policies")
            due_text = None
        with get_connection() as connection:
            consent = connection.execute(
                "SELECT role FROM messages WHERE id = ?", (int(consent_message_id),)
            ).fetchone()
            if consent is None or consent["role"] != "user":
                raise ValueError("Consent must reference a persisted user message")
            cursor = connection.execute("""
                INSERT INTO proactive_policies(kind, title, message, event_type, due_at,
                    cooldown_seconds, quiet_start, quiet_end, timezone_name,
                    enabled, consent_message_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """, (kind, title, message, event_name, due_text, cooldown_seconds,
                  quiet_start, quiet_end, str(timezone_name),
                  int(consent_message_id)))
            return cursor.lastrowid

    def revoke_policy(self, policy_id):
        with get_connection() as connection:
            cursor = connection.execute("""
                UPDATE proactive_policies SET enabled = 0, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND enabled = 1
            """, (int(policy_id),))
            return cursor.rowcount == 1

    def list_policies(self):
        with get_connection() as connection:
            return [dict(row) for row in connection.execute(
                "SELECT id, kind, title, event_type, due_at, enabled, last_triggered_at "
                "FROM proactive_policies ORDER BY id"
            ).fetchall()]

    def schedule_alert(self, kind: str, message: str, due_at, title: str = "") -> dict:
        kind = str(kind or "").strip().lower()
        if kind not in {"reminder", "alarm"}:
            raise ValueError("Alert kind must be 'reminder' or 'alarm'")
        message = str(message or "").strip()
        if not message or len(message) > 500:
            raise ValueError("Alert message must be 1..500 characters")
        title = str(title or "").strip()[:160] or ("Alarm" if kind == "alarm" else "Reminder")
        parsed_due = _parse_time(due_at)
        due_text = parsed_due.isoformat()
        with get_connection() as connection:
            _ensure_alerts_table(connection)
            cursor = connection.execute(
                """
                INSERT INTO scheduled_alerts(kind, title, message, due_at, status)
                VALUES (?, ?, ?, ?, 'pending')
                """,
                (kind, title, message, due_text),
            )
            alert_id = int(cursor.lastrowid)
        self._schedule_timer(alert_id, parsed_due)
        return {
            "ok": True,
            "id": alert_id,
            "kind": kind,
            "title": title,
            "message": message,
            "due_at": due_text,
            "status": "pending",
        }

    def list_alerts(self, include_completed: bool = False) -> list[dict]:
        with get_connection() as connection:
            _ensure_alerts_table(connection)
            if include_completed:
                rows = connection.execute(
                    "SELECT id, kind, title, message, due_at, status, triggered_at, created_at "
                    "FROM scheduled_alerts ORDER BY due_at ASC, id ASC"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT id, kind, title, message, due_at, status, triggered_at, created_at "
                    "FROM scheduled_alerts WHERE status = 'pending' ORDER BY due_at ASC, id ASC"
                ).fetchall()
            return [dict(row) for row in rows]

    def cancel_alert(self, alert_id: int) -> bool:
        aid = int(alert_id)
        self._cancel_timer(aid)
        with get_connection() as connection:
            _ensure_alerts_table(connection)
            cursor = connection.execute(
                """
                UPDATE scheduled_alerts
                SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'pending'
                """,
                (aid,),
            )
            return cursor.rowcount == 1

    def reload_timers(self) -> int:
        if self._closed:
            return 0
        with get_connection() as connection:
            _ensure_alerts_table(connection)
            rows = connection.execute(
                "SELECT id, due_at FROM scheduled_alerts WHERE status = 'pending' ORDER BY due_at ASC, id ASC"
            ).fetchall()
        scheduled = 0
        for row in rows:
            try:
                parsed_due = _parse_time(row["due_at"])
            except ValueError:
                continue
            self._schedule_timer(int(row["id"]), parsed_due)
            scheduled += 1
        return scheduled

    def close(self) -> None:
        with self._timer_lock:
            self._closed = True
            timers = list(self._timers.values())
            self._timers.clear()
        for timer in timers:
            try:
                timer.cancel()
            except Exception:
                pass

    def _cancel_timer(self, alert_id: int) -> None:
        with self._timer_lock:
            timer = self._timers.pop(int(alert_id), None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _schedule_timer(self, alert_id: int, due_at: datetime) -> None:
        with self._timer_lock:
            if self._closed:
                return
            existing = self._timers.pop(int(alert_id), None)
            if existing is not None:
                try:
                    existing.cancel()
                except Exception:
                    pass
            remaining = (due_at - datetime.now(timezone.utc)).total_seconds()
            delay = min(max(0.05, remaining), _MAX_TIMER_DELAY_SECONDS)
            timer = threading.Timer(delay, self._on_alert_timer, args=(int(alert_id),))
            timer.daemon = True
            timer.name = f"VESPER-Alert-{alert_id}"
            self._timers[int(alert_id)] = timer
            timer.start()

    def _on_alert_timer(self, alert_id: int) -> None:
        if self._closed:
            return
        now_value = datetime.now(timezone.utc)
        now_text = now_value.isoformat()
        suggestion = None
        reschedule_due = None
        with self._timer_lock:
            self._timers.pop(int(alert_id), None)
        try:
            with get_connection() as connection:
                _ensure_alerts_table(connection)
                row = connection.execute(
                    "SELECT * FROM scheduled_alerts WHERE id = ? AND status = 'pending'",
                    (int(alert_id),),
                ).fetchone()
                if row is None:
                    return
                due_dt = _parse_time(row["due_at"])
                if due_dt > now_value + timedelta(seconds=1):
                    reschedule_due = due_dt
                else:
                    cursor = connection.execute(
                        """
                        UPDATE scheduled_alerts
                        SET status = 'triggered', triggered_at = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ? AND status = 'pending'
                        """,
                        (now_text, int(alert_id)),
                    )
                    if cursor.rowcount == 1:
                        suggestion = self._alert_suggestion(row)
        except Exception:
            return
        if reschedule_due is not None and not self._closed:
            self._schedule_timer(alert_id, reschedule_due)
            return
        if suggestion is not None:
            self._dispatch_alert_suggestion(suggestion)

    def _alert_suggestion(self, row) -> dict:
        kind = row["kind"]
        return {
            "alert_id": row["id"],
            "kind": kind,
            "title": row["title"] or kind.title(),
            "message": row["message"],
            "due_at": row["due_at"],
            "trigger": "scheduled_alarm" if kind == "alarm" else "scheduled_reminder",
            "requires_user_approval": False,
        }

    def _dispatch_alert_suggestion(self, suggestion: dict) -> None:
        if suggestion.get("kind") == "alarm" and os.name == "nt":
            def _beep():
                try:
                    import winsound
                    for _ in range(3):
                        winsound.Beep(880, 250)
                except Exception:
                    pass
            threading.Thread(target=_beep, name="VESPER-Alarm-Beep", daemon=True).start()
        self._publish(suggestion)

    def collect_due_reminders(self, *, now=None):
        now_value = _parse_time(now or datetime.now(timezone.utc))
        now_text = now_value.isoformat()
        suggestions = []
        alert_suggestions = []
        with get_connection() as connection:
            rows = connection.execute("""
                SELECT * FROM proactive_policies
                WHERE enabled = 1 AND kind = 'reminder' AND due_at <= ? ORDER BY due_at, id
            """, (now_text,)).fetchall()
            eligible = [row for row in rows if not _is_quiet(row, now_value)]
            suggestions = [self._suggestion(row, "scheduled_reminder") for row in eligible]
            for row in eligible:
                connection.execute("""
                    UPDATE proactive_policies SET enabled = 0, last_triggered_at = ?,
                        updated_at = CURRENT_TIMESTAMP WHERE id = ?
                """, (now_text, row["id"]))

            _ensure_alerts_table(connection)
            alert_rows = connection.execute(
                """
                SELECT * FROM scheduled_alerts
                WHERE status = 'pending' AND due_at <= ?
                ORDER BY due_at ASC, id ASC
                """,
                (now_text,),
            ).fetchall()
            for row in alert_rows:
                cursor = connection.execute(
                    """
                    UPDATE scheduled_alerts
                    SET status = 'triggered', triggered_at = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'pending'
                    """,
                    (now_text, row["id"]),
                )
                if cursor.rowcount == 1:
                    self._cancel_timer(int(row["id"]))
                    alert_suggestions.append(self._alert_suggestion(row))
        for suggestion in suggestions:
            self._publish(suggestion)
        for alert_suggestion in alert_suggestions:
            self._dispatch_alert_suggestion(alert_suggestion)
        return suggestions + alert_suggestions

    def _on_event(self, event):
        now = datetime.now(timezone.utc)
        with get_connection() as connection:
            rows = connection.execute("""
                SELECT * FROM proactive_policies
                WHERE enabled = 1 AND kind = 'event_suggestion' AND event_type = ?
            """, (event.type.value,)).fetchall()
            suggestions = []
            for row in rows:
                last = _parse_time(row["last_triggered_at"]) if row["last_triggered_at"] else None
                if _is_quiet(row, now) or (last and now - last < timedelta(seconds=row["cooldown_seconds"])):
                    continue
                connection.execute("""
                    UPDATE proactive_policies SET last_triggered_at = ?,
                        updated_at = CURRENT_TIMESTAMP WHERE id = ?
                """, (now.isoformat(), row["id"]))
                suggestions.append(self._suggestion(row, "event_trigger"))
        for suggestion in suggestions:
            self._publish(suggestion)

    def _suggestion(self, row, trigger):
        return {"policy_id": row["id"], "kind": row["kind"], "title": row["title"],
                "message": row["message"], "trigger": trigger,
                "requires_user_approval": True}

    def _publish(self, suggestion):
        self.event_bus.publish(Event(EventType.PROACTIVE_SUGGESTION, data=suggestion,
                                     source="ProactiveService"))

    def review_objectives(self, *, as_of=None):
        """Return reviewable suggestions grounded in active plan records."""
        with get_connection() as connection:
            plan_ids = [row["id"] for row in connection.execute(
                "SELECT id FROM plans WHERE status = 'active' ORDER BY id"
            ).fetchall()]
        suggestions = []
        for plan_id in plan_ids:
            plan = self.planning.get_plan(plan_id, as_of=as_of)
            for task in plan["tasks"]:
                status = task["status"]
                if status in {"done", "cancelled"}:
                    continue
                open_blockers = [item for item in task["blockers"] if item["status"] == "open"]
                base = {
                    "suggestion_id": f"plan:{plan_id}:task:{task['id']}",
                    "plan_id": plan_id,
                    "task_id": task["id"],
                    "task_title": task["title"],
                    "task_status": status,
                    "requires_user_approval": True,
                }
                if status == "blocked" or open_blockers:
                    suggestions.append({
                        **base,
                        "kind": "blocked_task_review",
                        "recommendation": "Review the recorded blocker before continuing.",
                        "evidence": [{
                            "type": "blocker", "description": item["description"],
                            "certainty": item["certainty"],
                            "evidence_link_id": item["evidence_link_id"],
                        } for item in open_blockers],
                    })
                elif task["unmet_dependencies"]:
                    suggestions.append({
                        **base,
                        "kind": "dependency_review",
                        "recommendation": "Review the unfinished prerequisite tasks.",
                        "evidence": task["unmet_dependencies"],
                    })
                elif task["overdue"]:
                    suggestions.append({
                        **base,
                        "kind": "overdue_task_review",
                        "recommendation": "Review this unfinished task and its due date.",
                        "evidence": [{
                            "type": "due_date", "due_date": task["due_date"],
                            "due_date_valid": task["due_date_valid"],
                        }],
                    })
                else:
                    suggestions.append({
                        **base,
                        "kind": "unfinished_task_review",
                        "recommendation": "Review whether this task should be started or updated.",
                        "evidence": [{"type": "task_status", "status": status}],
                    })
        return suggestions

    def request_tool_action(self, name, arguments=None):
        """Queue an action through the central gate; this service never executes it.

        Uses the local_interactive origin so ordinary proactive actions flow
        through the same confirmation policy as direct user requests.
        Autonomous tool execution is disabled by constructor policy.
        """
        if self.orchestrator is None:
            return {"ok": False, "status": "unavailable", "reason": "No tool orchestrator configured"}
        try:
            return self.orchestrator.execute(name, arguments or {}, origin="local_interactive")
        except Exception:
            return {"ok": False, "status": "denied", "reason": "Authorization gate failed"}


def _parse_time(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("A timezone-aware ISO timestamp is required")
    if parsed.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _parse_clock(value):
    try:
        parsed = clock_time.fromisoformat(str(value))
    except ValueError:
        raise ValueError("Quiet-hour times must use HH:MM")
    if parsed.second or parsed.microsecond or parsed.tzinfo:
        raise ValueError("Quiet-hour times must use HH:MM")
    return parsed.strftime("%H:%M")


def _is_quiet(policy, instant):
    if not policy["quiet_start"] or not policy["quiet_end"]:
        return False
    local_time = instant.astimezone(ZoneInfo(policy["timezone_name"])).time().replace(tzinfo=None)
    start = clock_time.fromisoformat(policy["quiet_start"])
    end = clock_time.fromisoformat(policy["quiet_end"])
    return start <= local_time < end if start < end else local_time >= start or local_time < end


def validate_user_consent_message(message_id, kind):
    """Validate a user-authored, scope-specific proactive request for host callers."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT role, content FROM messages WHERE id = ?", (int(message_id),)
        ).fetchone()
    if row is None or row["role"] != "user":
        return False
    text = row["content"].casefold()
    phrases = {
        "reminder": ("remind me", "set a reminder", "schedule a reminder"),
        "event_suggestion": ("notify me when", "tell me when", "let me know when"),
    }.get(kind, ())
    return any(phrase in text for phrase in phrases)
