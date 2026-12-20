"""Dynamic Agent Creation — VESPER can create new specialist agents on demand.

When the user asks for a task and no existing agent is a good fit, VESPER
offers to create a new agent. The user must approve before anything is created.
The new agent:
  * Gets its own file in app/agents/agents_hub/
  * Picks tools from the existing model/tool list
  * Picks a model from available models (cloud + local fallback)
  * Gets a strong, helpful personality

Nothing is created or registered without explicit user approval.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.agents.agent import Agent, AgentManifest, ExecutionBudgets, ModelPolicy
from app.agents.model_policy import ModelEndpoint, get_policy
from app.core.orchestration_controller import OrchestrationController
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Strong, helpful personality templates by agent kind.
PERSONALITY_TEMPLATES: dict[str, str] = {
    "coding": (
        "You are VESPER's {name}, a skilled software engineer. You write clean, "
        "well-documented code, inspect existing files before editing, verify "
        "changes with sandboxed execution or tests, and never bypass "
        "PermissionManager. You speak to Prayag as 'Sir' and keep responses "
        "concise and practical."
    ),
    "research": (
        "You are VESPER's {name}, a thorough researcher. You use only approved "
        "search and fetch tools, return structured findings with sources, and "
        "never claim information you did not observe through a tool result. "
        "You speak to Prayag as 'Sir'."
    ),
    "automation": (
        "You are VESPER's {name}, a desktop automation specialist. You control "
        "applications, files, windows, and system settings through the shared "
        "authorization pipeline. Side-effecting actions require explicit "
        "confirmation. You speak to Prayag as 'Sir'."
    ),
    "communication": (
        "You are VESPER's {name}, a communication specialist. You handle "
        "emails, calendar events, tasks, and messages through approved "
        "connectors. You always confirm before sending or scheduling anything. "
        "You speak to Prayag as 'Sir'."
    ),
    "general": (
        "You are VESPER's {name}, a capable assistant. You use the approved "
        "tools available to you, respect PermissionManager, and speak to "
        "Prayag as 'Sir'. You are helpful, direct, and honest about what you "
        "can and cannot do."
    ),
}


@dataclass
class AgentProposal:
    """A proposed new agent awaiting user approval."""

    agent_id: str
    name: str
    kind: str
    description: str
    allowed_tools: list[str]
    model_endpoint: ModelEndpoint
    confirmation_id: str
    expires_at: float


class DynamicAgentCreator:
    """Proposes and creates new specialist agents on user request."""

    def __init__(
        self,
        agent_hub: Any,
        llm: Any = None,
        memory_service: Any = None,
    ):
        self.agent_hub = agent_hub
        self.llm = llm
        self.memory = memory_service
        self._pending: Dict[str, AgentProposal] = {}
        self._lock = threading.RLock()

    # -- public API -----------------------------------------------------

    def should_propose_agent(self, user_text: str) -> Optional[str]:
        """Return a suggested agent kind if the task needs a new agent.

        Returns None if an existing agent already covers the task.
        """
        low = str(user_text or "").lower()

        # Existing agent coverage check.
        existing_kinds = {
            "coding_agent": ("code", "python", "script", "program", "debug"),
            "browser_agent": ("browser", "chrome", "website", "web", "search"),
            "research_agent": ("research", "find", "investigate", "look up"),
            "system_agent": ("file", "folder", "app", "system", "desktop"),
            "morning_digest_agent": ("morning", "digest", "briefing"),
        }

        # If an existing agent's keyword domain matches, no new agent needed.
        for _agent_id, keywords in existing_kinds.items():
            if self.agent_hub is not None and self.agent_hub.get(_agent_id) is not None:
                if any(kw in low for kw in keywords):
                    return None

        # No existing agent fits — suggest creating one based on task type.
        # Order matters to disambiguate overlapping keywords ("task" appears
        # in both automation and communication; "python" in both research
        # and coding). More specific domains are checked first.
        if any(kw in low for kw in ("research", "find", "investigate", "look up", "search the web")):
            return "research"
        if any(kw in low for kw in ("code", "python", "script", "program", "debug", "build", "develop")):
            return "coding"
        if any(kw in low for kw in ("automate", "control app", "desktop", "system", "file", "folder")):
            return "automation"
        if any(kw in low for kw in ("email", "calendar", "schedule", "message")):
            return "communication"
        return "general"

    def propose_agent(
        self,
        agent_kind: str,
        task_description: str,
    ) -> AgentProposal:
        """Build a proposal for a new agent. Does NOT create it yet."""
        agent_id = self._generate_agent_id(agent_kind)
        name = f"{agent_kind.title()} Agent"
        description = (
            f"Dynamically created {agent_kind} agent for: {task_description[:120]}"
        )

        allowed_tools = self._select_tools_for_kind(agent_kind)

        policy = get_policy(f"dynamic_{agent_kind}_agent")
        model_endpoint = policy.primary

        confirmation_id = str(uuid.uuid4())[:12]
        expires_at = time.time() + 300  # 5 minutes

        proposal = AgentProposal(
            agent_id=agent_id,
            name=name,
            kind=agent_kind,
            description=description,
            allowed_tools=allowed_tools,
            model_endpoint=model_endpoint,
            confirmation_id=confirmation_id,
            expires_at=expires_at,
        )

        with self._lock:
            self._pending[confirmation_id] = proposal

        return proposal

    def confirm_and_create(
        self,
        confirmation_id: str,
        orchestrator: ToolOrchestrator,
        permission_manager: PermissionManager,
        orchestration_controller: Optional[OrchestrationController] = None,
    ) -> dict:
        """Create the agent after user confirmation. Registers it in the hub.

        Returns the created agent info.
        """
        with self._lock:
            proposal = self._pending.pop(confirmation_id, None)

        if proposal is None:
            return {"ok": False, "error": "No pending agent proposal or it has expired"}
        if time.time() > proposal.expires_at:
            with self._lock:
                self._pending.pop(confirmation_id, None)
            return {"ok": False, "error": "Proposal has expired"}

        # Create the agent file.
        result = self._write_agent_file(proposal)
        if not result["ok"]:
            return result

        # Instantiate and register the agent immediately.
        agent_class = self._load_agent_class(proposal.agent_id)
        controller = orchestration_controller or OrchestrationController()

        agent = agent_class(
            orchestrator=orchestrator,
            llm=self.llm,
            permission_manager=permission_manager,
            orchestration_controller=controller,
            enabled=True,
        )

        if self.agent_hub is not None:
            self.agent_hub.register(agent)

        # Persist registration so it survives restarts.
        self._save_pending_registration(proposal, agent_class.__name__)

        return {
            "ok": True,
            "agent_id": proposal.agent_id,
            "name": proposal.name,
            "kind": proposal.kind,
            "allowed_tools": proposal.allowed_tools,
            "model": (
                f"{proposal.model_endpoint.provider}/"
                f"{proposal.model_endpoint.model}"
            ),
            "message": (
                f"Created {proposal.name} ({proposal.agent_id}), Sir. "
                f"It is now registered and ready to help. "
                f"Tools: {', '.join(proposal.allowed_tools)}."
            ),
        }

    def list_pending(self) -> list[dict]:
        """List pending (unconfirmed) agent proposals."""
        with self._lock:
            now = time.time()
            return [
                {
                    "agent_id": p.agent_id,
                    "name": p.name,
                    "kind": p.kind,
                    "description": p.description,
                    "allowed_tools": p.allowed_tools,
                    "confirmation_id": p.confirmation_id,
                    "expires_in_seconds": max(0, int(p.expires_at - now)),
                }
                for p in self._pending.values()
                if p.expires_at > now
            ]

    def reject(self, confirmation_id: str) -> dict:
        with self._lock:
            proposal = self._pending.pop(confirmation_id, None)
        if proposal is None:
            return {"ok": False, "error": "No pending proposal"}
        return {
            "ok": True,
            "message": (
                f"Agent creation for {proposal.name} cancelled, Sir."
            ),
        }

    # -- internals --------------------------------------------------------

    def _generate_agent_id(self, kind: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_")
        timestamp = int(time.time()) % 100000
        agent_id = f"dynamic_{base}_{timestamp}"
        if not _AGENT_ID_RE.fullmatch(agent_id):
            agent_id = f"dynamic_agent_{timestamp}"
        return agent_id[:63]

    def _select_tools_for_kind(self, kind: str) -> list[str]:
        kind_tools = {
            "coding": [
                "read_file", "write_file", "create_file", "replace_text",
                "list_folder", "search_files", "codeact_python",
                "sandbox_run_python", "think",
            ],
            "research": [
                "web_search", "visit_url", "research_topic",
                "search_files", "read_file", "list_folder",
                "google_search", "search_youtube",
            ],
            "automation": [
                "open_application", "close_application",
                "list_folder", "read_file", "search_files",
                "get_system_status", "list_processes",
                "desktop_list_windows", "desktop_inspect_window",
                "control_volume", "set_volume",
            ],
            "communication": [
                "gmail_list_messages", "gmail_read_message",
                "gmail_send_message", "calendar_list_events",
                "calendar_create_event", "tasks_list",
                "tasks_create",
            ],
            "general": [
                "web_search", "visit_url", "read_file",
                "list_folder", "search_files", "get_system_status",
            ],
        }
        tools = kind_tools.get(kind, kind_tools["general"])
        available = set(self._registry_names())
        return [t for t in tools if t in available]

    def _registry_names(self) -> list[str]:
        """Best-effort list of registered tool names."""
        try:
            from app.tools.registry import registry as _reg
            return list(_reg.names()) if hasattr(_reg, "names") else []
        except Exception:
            return []

    def _write_agent_file(self, proposal: AgentProposal) -> dict:
        """Write the agent class file to agents_hub/."""
        filename = f"{proposal.agent_id}.py"
        path = Path("app/agents/agents_hub") / filename
        path.parent.mkdir(parents=True, exist_ok=True)

        class_name = "".join(
            part.capitalize() for part in proposal.agent_id.split("_")
        )
        personality = PERSONALITY_TEMPLATES.get(
            proposal.kind, PERSONALITY_TEMPLATES["general"]
        ).format(name=proposal.name)

        tool_list = ", ".join(f'"{t}"' for t in proposal.allowed_tools)

        content = f'''"""Dynamically created {proposal.name}.

Created on user request for: {proposal.description}
This agent is pluggable — edit or delete its file to change or remove it.
"""

from __future__ import annotations

from typing import Any, Optional

from app.agents.agent import Agent, AgentManifest, ExecutionBudgets, ModelPolicy
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager


class {class_name}(Agent):
    """{proposal.name}: {proposal.description}"""

    @classmethod
    def manifest_for(cls, *, enabled: bool = False) -> AgentManifest:
        return AgentManifest(
            id="{proposal.agent_id}",
            name="{proposal.name}",
            version="1.0.0",
            description="{proposal.description}",
            system_instructions={personality!r},
            model_policy=ModelPolicy(
                provider="{proposal.model_endpoint.provider}",
                model="{proposal.model_endpoint.model}",
            ),
            allowed_tools=({tool_list}),
            allowed_skills=(),
            context_policy="bounded",
            budgets=ExecutionBudgets(
                max_steps=10, max_timeout_seconds=300,
                max_delegation_depth=1, max_concurrent_calls=2,
            ),
            timeout_seconds=300,
            enabled=enabled,
        )

    def __init__(self, orchestrator: ToolOrchestrator, llm=None,
                 *, permission_manager: Optional[PermissionManager] = None,
                 orchestration_controller: Optional[OrchestrationController] = None,
                 enabled: bool = False):
        manifest = self.__class__.manifest_for(enabled=enabled)
        super().__init__(manifest, orchestrator, llm,
                         permission_manager=permission_manager,
                         orchestration_controller=orchestration_controller)


agent = {class_name}()
'''

        path.write_text(content, encoding="utf-8")
        return {"ok": True, "path": str(path), "class_name": class_name}

    def _load_agent_class(self, agent_id: str) -> type:
        """Load the agent class from its file."""
        path = Path("app/agents/agents_hub") / f"{agent_id}.py"
        if not path.is_file():
            raise FileNotFoundError(f"Agent file not found: {path}")
        class_name = "".join(part.capitalize() for part in agent_id.split("_"))
        spec = importlib.util.spec_from_file_location(
            f"agents_hub.{agent_id}", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, class_name)

    def _save_pending_registration(
        self, proposal: AgentProposal, class_name: str
    ) -> None:
        """Persist the registration info so main.py can complete it on restart."""
        reg_file = Path("app/agents/agents_hub") / "_pending_registrations.json"
        try:
            existing: list[dict] = []
            if reg_file.is_file():
                existing = json.loads(reg_file.read_text(encoding="utf-8"))
            existing.append(
                {
                    "agent_id": proposal.agent_id,
                    "class_name": class_name,
                    "kind": proposal.kind,
                    "allowed_tools": proposal.allowed_tools,
                }
            )
            reg_file.write_text(
                json.dumps(existing, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Could not save pending registration: %s", exc)


# Module-level default
_default_creator: Optional[DynamicAgentCreator] = None


def default_agent_creator(
    agent_hub: Any = None, llm: Any = None, memory_service: Any = None
) -> DynamicAgentCreator:
    global _default_creator
    if _default_creator is None:
        _default_creator = DynamicAgentCreator(
            agent_hub, llm=llm, memory_service=memory_service
        )
    return _default_creator
