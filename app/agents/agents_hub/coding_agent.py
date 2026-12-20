"""Coding Agent: bounded file editing, workspace inspection, and CodeAct Python.

Uses only approved tools from the shared registry; never bypasses PermissionManager.
Model routing prefers coding-optimized cloud endpoints with local Ollama fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.agents.agent import Agent, AgentManifest, ExecutionBudgets, ModelPolicy
from app.agents.model_router import ModelRouter, RoutingDecision, route_llm_for_decision
from app.agents.model_policy import get_policy
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)


class CodingAgent(Agent):
    """Generates, inspects, and debugs code files and runs sandboxed Python via CodeAct."""

    @classmethod
    def manifest_for(cls, *, enabled: bool = False) -> AgentManifest:
        return AgentManifest(
            id="coding_agent",
            name="Coding Agent",
            version="1.0.0",
            description="Generates, inspects, and debugs code files and runs "
                        "sandboxed Python via CodeAct.",
            system_instructions=(
                "You are VESPER's Coding Agent. Inspect existing files before "
                "editing, use targeted edits, and verify changes with sandboxed "
                "CodeAct or tests. Never bypass PermissionManager. Prefer the "
                "coding-optimized model when available; fall back to local Ollama."
            ),
            model_policy=ModelPolicy(provider="ollama"),
            allowed_tools=(
                "read_file", "write_file", "create_file", "replace_text",
                "list_folder", "search_files", "codeact_python",
                "sandbox_run_python", "think",
            ),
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
        self._model_router = ModelRouter(get_policy("coding_agent"))

    def route_model(self) -> RoutingDecision:
        """Return the best reachable model endpoint for this coding agent."""
        return self._model_router.route()

    def execute(self, objective: str, context: str = "", cancel_event=None) -> Any:
        """Execute with model routing applied before planning."""
        decision = self.route_model()
        logger.info(
            "CodingAgent routing model: %s/%s (%s)",
            decision.endpoint.provider, decision.endpoint.model, decision.reason,
        )
        orig_llm = self.llm
        self.llm = route_llm_for_decision(orig_llm, decision)
        try:
            return super().execute(objective, context=context, cancel_event=cancel_event)
        finally:
            self.llm = orig_llm
