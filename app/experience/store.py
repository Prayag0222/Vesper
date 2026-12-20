import json
import math
import re

from app.memory.database import get_connection


class ExperienceStore:
    """Persist operational interaction outcomes apart from personal memory."""

    def record(
        self,
        *,
        session_id,
        user_message_id,
        assistant_message_id,
        started_at,
        ended_at,
        duration_ms,
        response_status=None,
        task_outcome="unknown",
        outcome_evidence=None,
        status=None,
        error_type=None,
        tool_names=None,
        user_feedback=None,
        task_summary=None,
        result_summary=None,
        task_id=None,
        model_provider=None,
        model_name=None,
        agent_name=None,
        strategy_name=None,
        recovery_attempts=0,
        execution_evidence=None,
        resource_metrics=None,
    ):
        user_message_id = _resolve_message_id(user_message_id)
        assistant_message_id = _resolve_message_id(assistant_message_id)
        if response_status is None and status is not None:
            response_status = {
                "success": "generated",
                "error": "failed",
                "empty": "failed",
            }.get(status)
        if response_status not in {"generated", "failed"}:
            raise ValueError(
                f"Unsupported response status: {response_status}"
            )
        if task_outcome not in {
            "unknown",
            "succeeded",
            "failed",
            "partially_completed",
            "awaiting_clarification",
            "awaiting_authorization",
            "cancelled",
            "timed_out",
        }:
            raise ValueError(f"Unsupported task outcome: {task_outcome}")
        if task_outcome == "unknown":
            if outcome_evidence is not None:
                raise ValueError("Unknown outcomes must not claim evidence")
        elif (
            not isinstance(outcome_evidence, dict)
            or not str(outcome_evidence.get("source", "")).strip()
            or outcome_evidence.get("verified") is not True
        ):
            raise ValueError(
                "A non-unknown task outcome requires a source and verified=true"
            )
        if duration_ms < 0:
            raise ValueError("duration_ms cannot be negative")
        if isinstance(recovery_attempts, bool) or not isinstance(recovery_attempts, int) or recovery_attempts < 0:
            raise ValueError("recovery_attempts must be a non-negative integer")

        safe_steps = _sanitize_execution_evidence(execution_evidence)
        safe_resources = _sanitize_resource_metrics(resource_metrics)

        # Task/result text is deliberately caller-controlled and omitted by
        # default, so ordinary usage never copies private conversation text.
        if tool_names is not None and (not isinstance(tool_names, (list, tuple)) or len(tool_names) > 40):
            raise ValueError("tool_names must be a bounded list")
        safe_tools = json.dumps(
            list(dict.fromkeys(_optional_label(name) for name in (tool_names or []) if name))[:40],
            ensure_ascii=False,
        )
        safe_evidence = (
            json.dumps(
                {
                    "source": _optional_label(outcome_evidence["source"]),
                    "verified": True,
                },
                ensure_ascii=False,
            )
            if outcome_evidence is not None else None
        )
        legacy_status = (
            "success" if response_status == "generated" else "error"
        )
        with get_connection() as connection:
            cursor = connection.execute(
                """INSERT INTO experience_traces (
                    session_id, user_message_id, assistant_message_id,
                    started_at, ended_at, duration_ms, status,
                    response_status, task_outcome, outcome_evidence,
                    error_type, tool_names, user_feedback, task_summary,
                    result_summary, task_id, model_provider, model_name,
                    agent_name, strategy_name, recovery_attempts, execution_evidence,
                    resource_metrics
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    user_message_id,
                    assistant_message_id,
                    started_at,
                    ended_at,
                    float(duration_ms),
                    legacy_status,
                    response_status,
                    task_outcome,
                    safe_evidence,
                    error_type,
                    safe_tools,
                    user_feedback,
                    task_summary,
                    result_summary,
                    str(task_id)[:128] if task_id else None,
                    _optional_label(model_provider), _optional_label(model_name),
                    _optional_label(agent_name), _optional_label(strategy_name),
                    recovery_attempts, safe_steps, safe_resources,
                ),
            )
            return cursor.lastrowid

    def get(self, trace_id):
        with get_connection() as connection:
            row = connection.execute(
                "SELECT * FROM experience_traces WHERE id = ?",
                (trace_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["tool_names"] = json.loads(result["tool_names"])
        if result.get("execution_evidence") is not None:
            result["execution_evidence"] = json.loads(result["execution_evidence"])
        if result.get("resource_metrics") is not None:
            result["resource_metrics"] = json.loads(result["resource_metrics"])
        if result.get("outcome_evidence") is not None:
            result["outcome_evidence"] = json.loads(
                result["outcome_evidence"]
            )
        return result

    def list_for_session(self, session_id, limit=100):
        limit = max(1, min(int(limit), 500))
        with get_connection() as connection:
            rows = connection.execute(
                """SELECT * FROM experience_traces
                   WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["tool_names"] = json.loads(item["tool_names"])
            if item.get("execution_evidence") is not None:
                item["execution_evidence"] = json.loads(item["execution_evidence"])
            if item.get("resource_metrics") is not None:
                item["resource_metrics"] = json.loads(item["resource_metrics"])
            if item.get("outcome_evidence") is not None:
                item["outcome_evidence"] = json.loads(
                    item["outcome_evidence"]
                )
            results.append(item)
        return results

    def record_feedback(self, task_id, feedback, user_message_id):
        if feedback not in {"positive", "negative", "correction"}:
            raise ValueError("Feedback must be a supported categorical value")
        user_message_id = _resolve_message_id(user_message_id)
        with get_connection() as connection:
            message = connection.execute(
                "SELECT role FROM messages WHERE id = ?", (user_message_id,)
            ).fetchone()
            if message is None or message["role"] != "user":
                raise ValueError("Feedback must reference a persisted user message")
            cursor = connection.execute("""
                UPDATE experience_traces SET user_feedback = ?
                WHERE id = (SELECT id FROM experience_traces WHERE task_id = ?
                    ORDER BY id DESC LIMIT 1)
            """, (feedback, str(task_id)))
            if cursor.rowcount != 1:
                raise ValueError("No experience trace exists for that task")
            return True


def _resolve_message_id(reference):
    if isinstance(reference, dict) and "event" in reference:
        reference["event"].wait()
        if reference.get("error") is not None:
            return None
        return reference.get("message_id")
    return reference


def _optional_label(value):
    if value is None:
        return None
    return re.sub(r"[^A-Za-z0-9_.:/@+-]", "_", str(value))[:128]


def _sanitize_execution_evidence(rows):
    if rows is None:
        return None
    if not isinstance(rows, (list, tuple)) or len(rows) > 40:
        raise ValueError("execution_evidence must be a bounded list")
    allowed_status = {
        "started", "succeeded", "failed", "skipped", "awaiting_authorization",
        "unverified", "confirmation_required", "denied", "unavailable",
        "timeout", "cancelled", "not_executed",
    }
    safe = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("execution evidence entries must be objects")
        status = row.get("status")
        if status not in allowed_status:
            raise ValueError("execution evidence status is invalid")
        attempts = row.get("attempts", 0)
        duration = row.get("duration_ms")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not 0 <= attempts <= 100:
            raise ValueError("execution evidence attempts are invalid")
        if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0):
            raise ValueError("execution evidence duration is invalid")
        safe.append({
            "step_id": _optional_label(row.get("step_id")),
            "tool_name": _optional_label(row.get("tool_name")),
            "status": status,
            "attempts": attempts,
            "duration_ms": round(float(duration), 3) if duration is not None else None,
            "verification_source": _optional_label(row.get("verification_source")),
            "permission_decision": row.get("permission_decision") if row.get("permission_decision") in {
                "allowed", "confirmation_required", "denied", "not_required", "unknown"
            } else "unknown",
            "error_code": _optional_label(row.get("error_code")),
        })
    encoded = json.dumps(safe, ensure_ascii=True, separators=(",", ":"))
    if len(encoded) > 12_000:
        raise ValueError("execution evidence exceeds storage limit")
    return encoded


def _sanitize_resource_metrics(metrics):
    if metrics is None:
        return None
    if not isinstance(metrics, dict):
        raise ValueError("resource_metrics must be an object")
    allowed = {"vesper_process_rss_delta_bytes", "system_available_memory_delta_bytes"}
    safe = {}
    for key, value in metrics.items():
        if key not in allowed or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("resource_metrics contains unsupported data")
        safe[key] = int(value)
    return json.dumps(safe, separators=(",", ":"))
