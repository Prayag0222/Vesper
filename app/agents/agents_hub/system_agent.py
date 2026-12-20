"""System/Computer Agent: uses existing desktop, filesystem and system capabilities.

Uses only read_only/normal system tools from the shared registry.
Side-effecting operations require explicit confirmation.
Runs local-only (no cloud) by default.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.agents.agent import Agent, AgentManifest, ExecutionBudgets, ModelPolicy
from app.agents.model_router import ModelRouter, RoutingDecision, route_llm_for_decision
from app.agents.model_policy import get_policy
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)


class SystemAgent(Agent):
    """Uses existing desktop, filesystem and system capabilities through the shared pipeline."""

    @classmethod
    def manifest_for(cls, *, enabled: bool = False) -> AgentManifest:
        return AgentManifest(
            id="system_agent",
            name="System/Computer Agent",
            version="1.0.0",
            description="Uses existing desktop, filesystem and system capabilities "
                        "through the shared authorization pipeline.",
            system_instructions=(
                "You are VESPER's System/Computer Agent. Use only the approved "
                "system, desktop, and filesystem tools. Side-effecting operations "
                "(write, delete, close, control) require explicit confirmation. "
                "Never exceed approved local roots."
            ),
            model_policy=ModelPolicy(provider="ollama"),
            allowed_tools=("get_system_status", "list_processes", "read_file",
                           "list_folder", "search_files", "get_environment_snapshot",
                           "desktop_list_windows", "desktop_inspect_window"),
            allowed_skills=(),
            context_policy="bounded",
            budgets=ExecutionBudgets(max_steps=8, max_timeout_seconds=300,
                                     max_delegation_depth=1, max_concurrent_calls=2),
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
        self._model_router = ModelRouter(get_policy("system_agent"))

    def route_model(self) -> RoutingDecision:
        return self._model_router.route()

    def execute(self, objective: str, context: str = "", cancel_event=None) -> Any:
        decision = self.route_model()
        logger.info(
            "SystemAgent routing model: %s/%s (%s)",
            decision.endpoint.provider, decision.endpoint.model, decision.reason,
        )
        orig_llm = self.llm
        self.llm = route_llm_for_decision(orig_llm, decision)
        try:
            return super().execute(objective, context=context, cancel_event=cancel_event)
        finally:
            self.llm = orig_llm
