"""Bounded, checkpointed task execution through the shared tool boundary."""

from __future__ import annotations

import logging
import time

from app.agents.plan_contracts import resolve_references
from app.agents.planner import Planner
from app.agents.verifier import Verifier
from app.core.lifecycle_models import TaskStatus
from app.core.lifecycle_models import Task
from app.core.orchestration_controller import OrchestrationController
from app.planning.service import PlanningService
from app.tools.registry import orchestrator as shared_orchestrator

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """Executes validated plans; planning itself never has access to handlers."""

    def __init__(self, *, planner=None, executor=None, verifier=None, planning_service=None,
                 orchestration_controller=None, max_replans=2, max_attempts_per_step=2,
                 task_timeout_seconds=600, trace_repository=None):
        self.planner = planner or Planner()
        self.executor = executor or shared_orchestrator
        self.verifier = verifier or Verifier()
        self.planning_service = planning_service or PlanningService()
        self.lifecycle = orchestration_controller or OrchestrationController()
        self.max_replans = max(0, min(int(max_replans), 2))
        self.max_attempts_per_step = max(1, min(int(max_attempts_per_step), 2))
        self.task_timeout_seconds = max(1, min(int(task_timeout_seconds), 600))
        self._pending = {}

    def run(self, objective, *, llm=None, context="", task=None, cancel_event=None):
        if llm is None:
            return self._run_legacy_evaluation(objective)
        task = task or self.lifecycle.start_task(str(objective)[:2000])
        self.lifecycle.update_task_status(task, TaskStatus.RUNNING)
        deadline = time.monotonic() + self.task_timeout_seconds
        outputs, states, attempts = {}, {}, {}
        task.metadata["experience"] = {
            "tool_names": [], "execution_evidence": [], "recovery_attempts": 0,
            "verification_evidence": [], "verified_step_count": 0,
        }
        feedback = None
        for replan in range(self.max_replans + 1):
            if replan and task.status == TaskStatus.PARTIALLY_COMPLETED:
                self.lifecycle.update_task_status(task, TaskStatus.RUNNING)
            plan = self.planner.plan(objective, feedback=feedback, context=context,
                                     executor=self.executor, llm=llm)
            if plan is None:
                return self._finish(task, "failed", outputs, "No valid authorized plan was produced")
            try:
                checkpoint = self.planning_service.create_execution_checkpoint(task.task_id, objective, plan)
            except Exception as exc:
                return self._finish(task, "failed", outputs, f"Plan checkpoint conflict ({type(exc).__name__})")
            for row in checkpoint.get("steps", []):
                if row.get("execution_state") == "succeeded":
                    states[row["execution_step_key"]] = "succeeded"
            result = self._execute_plan(task, objective, plan, llm, context, deadline,
                                        outputs, states, attempts, cancel_event)
            if result["status"] != "replan":
                return result
            feedback = result.get("detail", "Step verification failed")
        return self._finish(task, "partially_completed", outputs, "Replan limit reached")

    def resume(self, task_id, *, llm, context=""):
        """Replan from persisted goal and skip verified steps; never replay completed effects."""
        checkpoint = self.planning_service.get_execution_checkpoint(task_id)
        if not checkpoint or checkpoint.get("execution_status") in {"completed", "cancelled"}:
            return {"ok": False, "status": "not_resumable", "task_id": str(task_id),
                    "detail": "No resumable task checkpoint was found"}
        task = Task(objective=checkpoint.get("goal_text") or checkpoint.get("title") or "Resume task",
                    task_id=str(task_id), status=TaskStatus.PARTIALLY_COMPLETED)
        return self.run(task.objective, llm=llm, context=context, task=task)

    def _run_legacy_evaluation(self, objective):
        """Keep IA-04's injected plan evaluator compatible; normal tasks require IA-08 plans."""
        from app.tools.contracts import ToolCall
        try:
            planned = self.planner.plan(objective, executor=self.executor)
        except TypeError:
            planned = self.planner.plan(objective)
        if not isinstance(planned, list) or any(not isinstance(item, ToolCall) for item in planned):
            return {"ok": False, "status": "no_plan", "results": []}
        results = self.executor.execute_plan(planned, origin="local_interactive")
        success = self.verifier.verify(results, self.executor)
        return {"ok": success, "status": "succeeded" if success else "failed", "results": results}

    def handle_confirmation(self, text):
        """Resume a paused in-process task only after explicit confirmation/rejection."""
        import re
        match = re.fullmatch(
            r"\s*(confirm|yes|approve|reject|no|cancel)(?:\s+(critical))?\s+([A-Za-z0-9_-]+)\s*",
            str(text), re.I,
        )
        if not match:
            return None
        action, critical, token = match.group(1).lower(), bool(match.group(2)), match.group(3)
        if critical and action != "confirm":
            return {"status": "invalid_confirmation", "message": "Use `confirm critical <token>` for critical actions."}
        pending = self._pending.pop(token, None)
        if pending is None:
            routed = self.executor.fast_route(str(text))
            if routed and routed.get("status") != "unhandled":
                return routed
            return {"status": "confirmation_not_found", "message": "That approval is expired or unavailable."}
        task, step, plan, remaining, objective, context, llm, deadline, outputs, states, attempts = pending
        if action in {"reject", "no", "cancel"}:
            self.executor.permissions.reject(token)
            self.planning_service.update_execution_step(task.task_id, step.step_id, "cancelled")
            return self._finish(task, "cancelled", outputs, "The requested action was declined.")
        confirmed = self.executor.confirm(token, strong_confirmation=critical)
        if confirmed.get("status") == "strong_confirmation_required":
            self._pending[token] = pending
            return {
                "status": "awaiting_authorization", "confirmation_id": token,
                "confirmation_command": confirmed.get("confirmation_command"),
                "message": f"Critical action requires strong confirmation. Reply `{confirmed.get('confirmation_command')}`.",
            }
        if not confirmed.get("ok"):
            self.planning_service.update_execution_step(task.task_id, step.step_id, "failed")
            return self._finish(task, "partially_completed", outputs, "Approval expired or the action became unavailable.")
        self.lifecycle.update_task_status(task, TaskStatus.RUNNING)
        self._complete_step(task, step, confirmed, llm, context, outputs, states, attempts)
        return self._continue(task, objective, plan, remaining, llm, context, deadline,
                              outputs, states, attempts, None)

    def _execute_plan(self, task, objective, plan, llm, context, deadline,
                      outputs, states, attempts, cancel_event):
        # Dependency order is topological while preserving the planner's order.
        remaining = list(plan.steps)
        ordered = []
        while remaining:
            ready = next((step for step in remaining if all(dep in {item.step_id for item in ordered}
                                                            for dep in step.depends_on)), None)
            if ready is None:
                return self._finish(task, "failed", outputs, "Plan dependency graph is invalid")
            ordered.append(ready)
            remaining.remove(ready)
        return self._continue(task, objective, plan, ordered, llm, context, deadline,
                              outputs, states, attempts, cancel_event)

    def _continue(self, task, objective, plan, ordered, llm, context, deadline,
                  outputs, states, attempts, cancel_event):
        total = len(ordered)
        for index, step in enumerate(ordered):
            if step.step_id in states and states[step.step_id] == "succeeded":
                continue
            if time.monotonic() >= deadline:
                return self._finish(task, "partially_completed", outputs, "Task time limit reached")
            if cancel_event is not None and cancel_event.is_set():
                return self._finish(task, "cancelled", outputs, "Task was cancelled")
            conditional_dependency = step.condition["step_id"] if step.condition else None
            prerequisites = [dep for dep in step.depends_on if dep != conditional_dependency]
            if any(states.get(dep) != "succeeded" for dep in prerequisites):
                states[step.step_id] = "skipped"
                self._persist_step(task, step, "skipped", attempts)
                continue
            if step.condition and states.get(conditional_dependency) != step.condition["status"]:
                states[step.step_id] = "skipped"
                self._persist_step(task, step, "skipped", attempts)
                continue
            self.lifecycle.report_step(task, step.step_id, "started", progress=index / max(1, total))
            self.planning_service.update_execution_checkpoint(task.task_id, "running", index / max(1, total), current_step=step.step_id)
            try:
                arguments = resolve_references(step.arguments, outputs)
            except ValueError as exc:
                states[step.step_id] = "failed"
                self._persist_step(task, step, "failed", attempts)
                return self._finish(task, "partially_completed", outputs, str(exc))
            spec = self.executor.registry.get(step.tool_name)
            if spec is None or not spec.available or spec.risk == "blocked" or not self.executor.permissions.is_authorized(spec):
                states[step.step_id] = "failed"
                self._persist_step(task, step, "failed", attempts)
                return self._finish(task, "awaiting_authorization", outputs, "A required capability is unavailable or unauthorized")
            if spec.risk != "read_only" and step.verification is None:
                states[step.step_id] = "failed"
                self._persist_step(task, step, "failed", attempts)
                return self._finish(task, "failed", outputs,
                                    "A side-effecting step requires an independent read-only verification")
            if spec.risk == "read_only" and step.retry_safe:
                max_attempts = self.max_attempts_per_step
            else:
                max_attempts = 1
            action = None
            for _ in range(max_attempts):
                attempts[step.step_id] = attempts.get(step.step_id, 0) + 1
                call_started = time.monotonic()
                self._persist_step(task, step, "running", attempts, tool_name=step.tool_name)
                action = self.executor.execute(step.tool_name, arguments, provider="agent_execution",
                                               origin="local_interactive")
                trace = task.metadata["experience"]
                if step.tool_name not in trace["tool_names"]:
                    trace["tool_names"].append(step.tool_name)
                trace["execution_evidence"].append({
                    "step_id": step.step_id, "tool_name": step.tool_name,
                    "status": action.get("status", "failed"),
                    "attempts": attempts[step.step_id],
                    "duration_ms": action.get("execution_duration", time.monotonic() - call_started) * 1000,
                    "permission_decision": (
                        "confirmation_required" if action.get("status") == "confirmation_required" else
                        "denied" if action.get("status") == "denied" else
                        "allowed" if action.get("ok") else "unknown"
                    ),
                    "error_code": action.get("error_code"),
                })
                trace["recovery_attempts"] += int(attempts[step.step_id] > 1)
                if action.get("status") != "confirmation_required":
                    break
                # Preserve task continuity for every authorization pause.
                token = action.get("confirmation_id")
                self._pending[token] = (task, step, plan, ordered[index + 1:], objective, context,
                                        llm, deadline, outputs, states, attempts)
                states[step.step_id] = "awaiting_authorization"
                self._persist_step(task, step, "awaiting_authorization", attempts, call_id=action.get("call_id"))
                self.lifecycle.update_task_status(task, TaskStatus.AWAITING_AUTHORIZATION)
                self.planning_service.update_execution_checkpoint(task.task_id, "awaiting_authorization",
                    index / max(1, total), current_step=step.step_id)
                action["task_id"] = task.task_id
                return action
            if action and action.get("status") == "confirmation_required":
                self.lifecycle.update_task_status(task, TaskStatus.AWAITING_AUTHORIZATION)
                return self._finish(task, "awaiting_authorization", outputs, "Explicit authorization is required")
            if not action or not action.get("ok"):
                states[step.step_id] = "failed"
                self._persist_step(task, step, "failed", attempts, call_id=(action or {}).get("call_id"))
                recoverable_branch = any(
                    candidate.condition is not None
                    and candidate.condition["step_id"] == step.step_id
                    and candidate.condition["status"] == "failed"
                    for candidate in ordered[index + 1:]
                )
                if recoverable_branch:
                    continue
                return self._finish(task, "partially_completed" if outputs else "failed", outputs,
                                    "Tool execution failed; no automatic retry for side effects")
            verification_outputs = dict(outputs)
            verification_outputs[step.step_id] = {"output": action.get("result", action)}
            verification = self.verifier.verify_step(step, action, self.executor,
                                                     outputs=verification_outputs)
            if verification.get("verification_call_id") or verification.get("verified"):
                task.metadata["experience"]["verification_evidence"].append({
                    "step_id": step.step_id,
                    "source": "independent_read_only_tool" if step.verification else "read_only_tool_result",
                })
                task.metadata["experience"]["execution_evidence"][-1].update({
                    "verification_source": "independent_read_only_tool" if step.verification else "read_only_tool_result"
                })
            if not verification.get("verified"):
                states[step.step_id] = "unverified"
                self._persist_step(task, step, "unverified", attempts, call_id=action.get("call_id"))
                if index == total - 1:
                    return self._finish(task, "replan", outputs, verification.get("evidence", "Step not verified"))
                return self._finish(task, "partially_completed", outputs, verification.get("evidence", "Step not verified"))
            self._complete_step(task, step, action, llm, context, outputs, states, attempts,
                                verification=verification)
            self.lifecycle.report_step(task, step.step_id, "completed", progress=(index + 1) / max(1, total))
        handled_failures = {
            step.condition["step_id"] for step in ordered
            if step.condition and step.condition["status"] == "failed"
            and states.get(step.step_id) == "succeeded"
        }
        unhandled_failures = {
            step.step_id for step in ordered if states.get(step.step_id) == "failed"
        } - handled_failures
        if unhandled_failures:
            status = "partially_completed" if outputs else "failed"
            return self._finish(task, status, outputs,
                                "One or more failed steps had no successful recovery branch")
        return self._finish(task, "completed", outputs, "All plan steps passed their required verification")

    def _complete_step(self, task, step, action, llm, context, outputs, states, attempts, verification=None):
        if verification is None:
            verification_outputs = dict(outputs)
            verification_outputs[step.step_id] = {"output": action.get("result", action)}
            verification = self.verifier.verify_step(step, action, self.executor,
                                                     outputs=verification_outputs)
        if not verification.get("verified"):
            states[step.step_id] = "unverified"
            self._persist_step(task, step, "unverified", attempts, call_id=action.get("call_id"))
            return
        result = action.get("result", action)
        if not isinstance(result, (dict, list, str, int, float, bool, type(None))):
            result = str(type(result).__name__)
        outputs[step.step_id] = {"output": result}
        states[step.step_id] = "succeeded"
        task.metadata["experience"]["verified_step_count"] += 1
        self._persist_step(task, step, "succeeded", attempts, call_id=action.get("call_id"),
                           tool_name=step.tool_name,
                           evidence_summary=verification.get("evidence", "Verified"))

    def _persist_step(self, task, step, status, attempts, **kwargs):
        self.planning_service.update_execution_step(task.task_id, step.step_id, status,
            attempt_count=attempts.get(step.step_id, 0), **kwargs)

    def _finish(self, task, status, outputs, detail):
        mapped = {
            "completed": (TaskStatus.COMPLETED, "completed"),
            "failed": (TaskStatus.FAILED, "failed"),
            "cancelled": (TaskStatus.CANCELLED, "cancelled"),
            "awaiting_authorization": (TaskStatus.AWAITING_AUTHORIZATION, "awaiting_authorization"),
            "awaiting_clarification": (TaskStatus.AWAITING_CLARIFICATION, "awaiting_clarification"),
            "partially_completed": (TaskStatus.PARTIALLY_COMPLETED, "partially_completed"),
            "replan": (TaskStatus.PARTIALLY_COMPLETED, "partially_completed"),
        }
        task_status, checkpoint_status = mapped[status]
        try:
            self.planning_service.update_execution_checkpoint(task.task_id, checkpoint_status,
                task.progress, current_step=task.current_step, error=detail if status != "completed" else None)
        except Exception:
            logger.debug("Execution checkpoint update failed", exc_info=True)
        if task.status != task_status:
            try:
                self.lifecycle.update_task_status(task, task_status, error=detail if status in {"failed", "partially_completed"} else None)
            except ValueError:
                pass
        experience = task.metadata.get("experience", {})
        evidence_source = None
        outcome = "unknown"
        if status == "completed" and experience.get("verified_step_count", 0):
            outcome, evidence_source = "succeeded", "independent_step_verification"
        elif status == "partially_completed" and experience.get("verified_step_count", 0):
            outcome, evidence_source = "partially_succeeded", "independent_partial_step_verification"
        return {
            "ok": status == "completed", "status": status, "task_id": task.task_id,
            "completed_steps": sum(1 for _ in outputs), "detail": str(detail)[:500],
            "tool_names": list(experience.get("tool_names", [])),
            "execution_evidence": list(experience.get("execution_evidence", [])),
            "recovery_attempts": int(experience.get("recovery_attempts", 0)),
            "verification_evidence": list(experience.get("verification_evidence", [])),
            "task_outcome": outcome,
            "outcome_evidence": ({"source": evidence_source, "verified": True}
                                  if evidence_source else None),
        }
