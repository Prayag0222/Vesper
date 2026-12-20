"""Morning Digest Agent: scheduled autonomous agent that produces a TTS-ready
daily briefing from available local information (system status, reminders,
memory highlights, and scheduled tasks).

Runs through the shared Agent/ExecutionEngine pipeline so every data fetch is
authorized through PermissionManager. No autonomous execution -- it gathers
read-only information and returns a structured digest for the user.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.agents.agent import Agent, AgentManifest, ExecutionBudgets, ModelPolicy
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)


class MorningDigestAgent(Agent):
    """Scheduled autonomous agent that compiles a morning briefing.

    Gathers read-only signals the user has authorized (system status, pending
    reminders, recent structured memories) and returns a concise digest
    suitable for TTS playback. Never executes side effects without approval.
    """

    @classmethod
    def manifest_for(cls, *, enabled: bool = False) -> AgentManifest:
        return AgentManifest(
            id="morning_digest_agent",
            name="Morning Digest Agent",
            version="1.0.0",
            description="Compiles a scheduled morning briefing from authorized "
                        "read-only signals for TTS playback.",
            system_instructions=(
                "You are VESPER's Morning Digest Agent. Your job is to compile a "
                "short, spoken-style daily briefing from authorized read-only "
                "signals: system status, pending reminders, and recent memory "
                "highlights. Return ONLY the briefing text as a single spoken "
                "paragraph (2-4 sentences). Do not invent data. Do not call "
                "side-effecting tools. Respect confirmation requirements."
            ),
            model_policy=ModelPolicy(provider="ollama"),
            allowed_tools=(
                "get_system_status",
                "list_folder",
                "read_file",
                "search_files",
                "get_environment_snapshot",
            ),
            allowed_skills=(),
            context_policy="bounded",
            budgets=ExecutionBudgets(
                max_steps=6, max_timeout_seconds=300,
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

    def build_briefing(self, context: str = "") -> str:
        """Run the digest and return a spoken-style briefing string.

        Falls back to a deterministic summary if no LLM plan is produced.
        """
        result = self.execute(
            objective="Compile a concise morning briefing from authorized "
                      "read-only signals: system status, pending reminders, "
                      "and recent memory highlights.",
            context=context,
        )
        if result.ok:
            return result.detail or "Good morning. Your systems are ready."
        logger.warning(
            "Morning digest failed (%s): %s", result.status, result.detail
        )
        return "Good morning. I was unable to compile a full briefing right now."
