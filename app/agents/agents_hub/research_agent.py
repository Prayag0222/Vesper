"""Research Agent: bounded research using approved search/fetch capabilities.

Returns structured findings with sources. Uses only read_only/search tools
from the shared registry; never bypasses PermissionManager.
Model routing prefers reasoning-optimized cloud endpoints with search.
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


class ResearchAgent(Agent):
    """Performs bounded research using approved search/fetch capabilities."""

    @classmethod
    def manifest_for(cls, *, enabled: bool = False) -> AgentManifest:
        return AgentManifest(
            id="research_agent",
            name="Research Agent",
            version="1.0.0",
            description="Performs bounded research using approved search/fetch "
                        "capabilities and returns structured findings with sources.",
            system_instructions=(
                "You are VESPER's Research Agent. Use only the approved search "
                "and fetch tools to gather information. Return structured findings "
                "with source URLs. Never claim information you did not observe "
                "through a tool result. Respect confirmation requirements."
            ),
            model_policy=ModelPolicy(provider="ollama"),
            allowed_tools=("google_search", "search_youtube", "search_files",
                           "list_folder", "read_file", "inspect_file",
                           "web_search", "visit_url", "research_topic"),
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
        self._model_router = ModelRouter(get_policy("research_agent"))

    def route_model(self) -> RoutingDecision:
        return self._model_router.route()

    def execute(self, objective: str, context: str = "", cancel_event=None) -> Any:
        decision = self.route_model()
        logger.info(
            "ResearchAgent routing model: %s/%s (%s)",
            decision.endpoint.provider, decision.endpoint.model, decision.reason,
        )
        orig_llm = self.llm
        self.llm = route_llm_for_decision(orig_llm, decision)
        try:
            return super().execute(objective, context=context, cancel_event=cancel_event)
        finally:
            self.llm = orig_llm
