"""Modular agent infrastructure built on the shared tool execution pipeline.

This file contains the *base* agent machinery only:

- ``AgentManifest``, ``ModelPolicy``, ``ExecutionBudgets`` -- declarative
  metadata for an agent (tools, model policy, budgets). Manifests are data,
  not authority.
- ``AgentResult`` -- structured result of an agent run.
- ``Agent`` -- base reasoning worker. All tool execution goes through
  ``ToolOrchestrator -> PermissionManager``; agents never bypass
  authorization and never register tools themselves.
- ``AgentHub`` / ``agent_hub`` -- in-process agent registry and delegation bus.

Concrete specialist agents (Coding, Browser, Research, System, MorningDigest)
live in ``app/agents/agents_hub/`` -- one file per agent -- so the code base
stays modular and pluggable.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.events import Event, EventType, event_bus
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.agents.planner import Planner
from app.agents.verifier import Verifier
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 12
MAX_AGENT_TIMEOUT_SECONDS = 600
MAX_DELEGATION_DEPTH = 5
MAX_CONCURRENT_CALLS = 8
MAX_INSTRUCTION_CHARS = 8192
MAX_DESCRIPTION_CHARS = 2048
MAX_NAME_CHARS = 256
MAX_VERSION_CHARS = 64
MAX_OBJECTIVE_CHARS = 2000


@dataclass(frozen=True)
class ModelPolicy:
    """Model/provider policy for an agent. Provider pinning, no fallback."""

    provider: str = "ollama"
    model: Optional[str] = None
    temperature: float = 0.72
    num_ctx: int = 2048

    def __post_init__(self):
        if self.provider not in {"ollama", "groq", "gemini"}:
            raise ValueError("Model provider must be ollama, groq, or gemini")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("Model must be a non-empty string when provided")
        if not 0 < self.num_ctx <= 128000:
            raise ValueError("Context window must be between 1 and 128000")


@dataclass(frozen=True)
class ExecutionBudgets:
    """Bounded execution and delegation budgets for an agent."""

    max_steps: int = 12
    max_timeout_seconds: int = 600
    max_delegation_depth: int = 3
    max_concurrent_calls: int = 4

    def __post_init__(self):
        if not 1 <= self.max_steps <= MAX_AGENT_STEPS:
            raise ValueError(f"max_steps must be between 1 and {MAX_AGENT_STEPS}")
        if not 1 <= self.max_timeout_seconds <= MAX_AGENT_TIMEOUT_SECONDS:
            raise ValueError(f"max_timeout_seconds must be between 1 and {MAX_AGENT_TIMEOUT_SECONDS}")
        if not 1 <= self.max_delegation_depth <= MAX_DELEGATION_DEPTH:
            raise ValueError(f"max_delegation_depth must be between 1 and {MAX_DELEGATION_DEPTH}")
        if not 1 <= self.max_concurrent_calls <= MAX_CONCURRENT_CALLS:
            raise ValueError(f"max_concurrent_calls must be between 1 and {MAX_CONCURRENT_CALLS}")


@dataclass(frozen=True)
class AgentManifest:
    """Validated definition of a specialist agent.

    Agent manifests are metadata, not executable authority. The host controls
    enablement and the PermissionManager controls tool authorization.
    """

    id: str
    name: str
    version: str
    description: str
    system_instructions: str
    model_policy: ModelPolicy
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)
    allowed_skills: tuple[str, ...] = field(default_factory=tuple)
    context_policy: str = "bounded"
    budgets: ExecutionBudgets = field(default_factory=ExecutionBudgets)
    timeout_seconds: int = 600
    cancellation_supported: bool = True
    enabled: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.id):
            raise ValueError("Agent id must be a bounded identifier")
        if not self.name.strip() or len(self.name) > MAX_NAME_CHARS:
            raise ValueError(f"Agent name is required and at most {MAX_NAME_CHARS} chars")
        if not self.version.strip() or len(self.version) > MAX_VERSION_CHARS:
            raise ValueError(f"Agent version is required and at most {MAX_VERSION_CHARS} chars")
        if not self.description.strip() or len(self.description) > MAX_DESCRIPTION_CHARS:
            raise ValueError(f"Agent description is required and at most {MAX_DESCRIPTION_CHARS} chars")
        if not self.system_instructions.strip() or len(self.system_instructions) > MAX_INSTRUCTION_CHARS:
            raise ValueError(f"Agent system instructions are required and at most {MAX_INSTRUCTION_CHARS} chars")
        if self.context_policy not in {"bounded", "full"}:
            raise ValueError("context_policy must be 'bounded' or 'full'")
        if not 1 <= self.timeout_seconds <= MAX_AGENT_TIMEOUT_SECONDS:
            raise ValueError(f"Agent timeout must be between 1 and {MAX_AGENT_TIMEOUT_SECONDS} seconds")
        _ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
        for ref in (*self.allowed_tools, *self.allowed_skills):
            if not _ID.fullmatch(ref):
                raise ValueError(f"Tool/skill reference is not a bounded identifier: {ref}")


@dataclass(frozen=True)
class AgentResult:
    """Structured result returned by an agent execution."""

    ok: bool
    status: str
    agent_id: str
    task_id: str
    detail: str = ""
    outputs: Dict[str, Any] = field(default_factory=dict)
    tool_names: List[str] = field(default_factory=list)
    execution_evidence: List[Dict[str, Any]] = field(default_factory=list)
    delegation_depth: int = 0


class Agent:
    """A specialized reasoning worker that executes through the shared pipeline.

    All tool execution goes through ToolOrchestrator.dispatch(), which enforces
    PermissionManager authorization. Agents cannot register tools, grant
    permissions, or bypass the permission system.
    """

    def __init__(self, manifest: AgentManifest, orchestrator: ToolOrchestrator,
                 llm=None, *, permission_manager: Optional[PermissionManager] = None,
                 orchestration_controller: Optional[OrchestrationController] = None,
                 delegation_depth: int = 0):
        self.manifest = manifest
        self.id = manifest.id
        self.enabled = manifest.enabled
        self.orchestrator = orchestrator
        self.llm = llm
        self.permission_manager = permission_manager or PermissionManager()
        self.lifecycle = orchestration_controller or OrchestrationController()
        self.planner = Planner(max_steps=manifest.budgets.max_steps)
        self.verifier = Verifier()
        self.delegation_depth = delegation_depth

    @property
    def name(self) -> str:
        return self.manifest.name

    def execute(self, objective: str, context: str = "", cancel_event=None) -> AgentResult:
        """Execute a task through the shared pipeline. Never bypasses authorization."""
        if not self.enabled:
            return AgentResult(
                ok=False, status="disabled", agent_id=self.id,
                task_id="", detail="Agent is not enabled",
            )

        if not objective or not objective.strip() or len(objective) > MAX_OBJECTIVE_CHARS:
            return AgentResult(
                ok=False, status="invalid_objective", agent_id=self.id,
                task_id="", detail="Objective is missing or too long",
            )

        if self.delegation_depth >= self.manifest.budgets.max_delegation_depth:
            return AgentResult(
                ok=False, status="delegation_limit_reached", agent_id=self.id,
                task_id="",
                detail=f"Delegation depth {self.delegation_depth} exceeds budget "
                       f"{self.manifest.budgets.max_delegation_depth}",
            )

        task = self.lifecycle.start_task(objective[:MAX_OBJECTIVE_CHARS])
        self.lifecycle.update_task_status(task, TaskStatus.RUNNING)
        deadline = time.monotonic() + self.manifest.timeout_seconds

        try:
            if self.llm is not None:
                plan = self.planner.plan(
                    objective, context=context,
                    executor=self.orchestrator, llm=self.llm,
                )
                if plan is None:
                    return self._finish(task, "failed", {},
                                        "No valid authorized plan was produced")
                return self._execute_plan(task, objective, plan, context,
                                          deadline, cancel_event)
            # Direct execution without planning: single-shot tool resolution
            return self._execute_direct(task, objective, context, cancel_event)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Agent %s execution failed", self.id)
            return self._finish(task, "failed", {},
                                f"Agent execution error: {type(exc).__name__}")

    def _execute_plan(self, task, objective, plan, context, deadline, cancel_event):
        from app.agents.execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            planner=self.planner,
            executor=self.orchestrator,
            verifier=self.verifier,
            orchestration_controller=self.lifecycle,
            max_replans=2,
            max_attempts_per_step=2,
            task_timeout_seconds=self.manifest.timeout_seconds,
        )
        return engine.run(
            objective, llm=self.llm, context=context, task=task,
            cancel_event=cancel_event,
        )

    def _execute_direct(self, task, objective, context, cancel_event):
        """Single-shot execution: resolve the most relevant tool and dispatch once.

        Only tools without required arguments can run in direct mode; tools
        requiring arguments need a planning round so the LLM supplies them.
        """
        schemas = self.orchestrator.authorized_schemas(
            objective, limit=1,
            include=tuple(self.manifest.allowed_tools) or None,
        )
        if not schemas:
            return self._finish(task, "no_tool", {},
                                "No authorized tool matches the objective")
        name = schemas[0].get("function", {}).get("name", "")
        spec = self.orchestrator.registry.get(name)
        if spec is None or spec.risk == "blocked":
            return self._finish(task, "denied", {},
                                f"Tool {name} is not authorized for execution")
        required = spec.parameters.get("required", [])
        if required:
            return self._finish(task, "confirmation_required", {},
                                f"Tool {name} requires arguments: {', '.join(required)}")
        decision, _reason = self.permission_manager.decision(
            spec, {}, origin=self.permission_manager.LOCAL_INTERACTIVE,
        )
        if decision != "allow":
            return self._finish(task, "confirmation_required", {},
                                f"Tool {name} requires explicit confirmation")
        result = self.orchestrator.execute(name, {}, provider="agent_execution",
                                            origin="local_interactive")
        task.metadata["experience"] = {
            "tool_names": [name],
            "execution_evidence": [{
                "tool_name": name, "status": result.get("status", "failed"),
                "error_code": result.get("error_code"),
            }],
        }
        return self._finish(
            task, "completed" if result.get("ok") else "failed",
            {name: result}, result.get("error", ""),
        )

    def _finish(self, task, status, outputs, detail):
        mapped = {
            "completed": TaskStatus.COMPLETED,
            "failed": TaskStatus.FAILED,
            "cancelled": TaskStatus.CANCELLED,
            "no_tool": TaskStatus.FAILED,
            "denied": TaskStatus.FAILED,
            "confirmation_required": TaskStatus.AWAITING_AUTHORIZATION,
        }
        task_status = mapped.get(status, TaskStatus.FAILED)
        try:
            self.lifecycle.update_task_status(
                task, task_status,
                error=detail if status in {"failed", "denied"} else None,
            )
        except ValueError:
            pass
        evidence = task.metadata.get("experience", {})
        return AgentResult(
            ok=status in {"completed"},
            status=status,
            agent_id=self.id,
            task_id=task.task_id,
            detail=str(detail)[:500],
            outputs=outputs,
            tool_names=list(evidence.get("tool_names", [])),
            execution_evidence=list(evidence.get("execution_evidence", [])),
            delegation_depth=self.delegation_depth,
        )

    def delegate(self, sub_agent: "Agent", objective: str, context: str = "") -> AgentResult:
        """Delegate a bounded sub-task to another agent."""
        if self.delegation_depth >= self.manifest.budgets.max_delegation_depth:
            return AgentResult(
                ok=False, status="delegation_limit_reached", agent_id=self.id,
                task_id="",
                detail="Delegation depth budget exhausted",
            )
        if not sub_agent.enabled:
            return AgentResult(
                ok=False, status="delegate_disabled", agent_id=self.id,
                task_id="", detail=f"Delegate agent {sub_agent.id} is not enabled",
            )
        return sub_agent.execute(
            objective, context=context,
            cancel_event=None,
        )


# ---------------------------------------------------------------------------
# Agent-to-agent message bus and delegation hub (single instance)
# ---------------------------------------------------------------------------

class AgentHub:
    """Lightweight in-process agent-to-agent message bus and delegation hub."""

    def __init__(self):
        import threading

        self._agents: Dict[str, Agent] = {}
        self._messages: List[Dict[str, Any]] = []
        self._lock = threading.RLock()

    def register(self, agent: Agent) -> None:
        with self._lock:
            self._agents[agent.id] = agent

    def get(self, agent_id: str) -> Optional[Agent]:
        with self._lock:
            return self._agents.get(str(agent_id or "").strip())

    def list_agents(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": a.id,
                    "name": a.name,
                    "enabled": bool(a.enabled),
                    "description": a.manifest.description,
                    "allowed_tools": list(a.manifest.allowed_tools),
                }
                for a in self._agents.values()
            ]

    def send_message(self, sender_id: str, recipient_id: str, message: str) -> Dict[str, Any]:
        sender = str(sender_id or "coordinator").strip()[:64]
        recipient = str(recipient_id or "").strip()[:64]
        body = str(message or "").strip()[:2000]
        if not recipient or not body:
            return {"ok": False, "error": "recipient_id and message are required"}
        with self._lock:
            target = self._agents.get(recipient)
            if target is None:
                return {"ok": False, "error": f"Unknown agent '{recipient}'"}
            record = {
                "sender_id": sender,
                "recipient_id": recipient,
                "message": body,
                "timestamp": time.time(),
            }
            self._messages.append(record)
            if len(self._messages) > 200:
                del self._messages[:-200]
        return {"ok": True, "delivered": True, "recipient_id": recipient}

    def messages_for(self, agent_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [m for m in self._messages if m["recipient_id"] == agent_id]

    def delegate_task(
        self,
        recipient_id: str,
        objective: str,
        *,
        sender_id: str = "coordinator",
        context: str = "",
    ) -> AgentResult:
        with self._lock:
            target = self._agents.get(str(recipient_id or "").strip())
            sender = self._agents.get(str(sender_id or "").strip())
        if target is None:
            return AgentResult(
                ok=False, status="not_found", agent_id=str(recipient_id),
                task_id="", detail=f"Agent '{recipient_id}' is not registered",
            )
        if sender is not None:
            return sender.delegate(target, objective, context=context)
        return target.execute(objective, context=context)


agent_hub = AgentHub()


# Backward-compatible re-exports of concrete specialty agents.
# Their canonical homes are app/agents/agents_hub/*.  Importing here (after the
# base classes are defined) avoids circular imports while keeping existing
# imports (tests, main.py, callers) working without changes.
from app.agents.agents_hub import (  # noqa: E402
    BrowserAgent,
    CodingAgent,
    MorningDigestAgent,
    ResearchAgent,
    SystemAgent,
)
