"""Specialist agent packages (Agents Hub).

Each file in this folder is a self-contained, pluggable agent with its own
manifest (allowed tools, model policy, budgets). To add a new agent:

1. Create `app/agents/agents_hub/<name>_agent.py` subclassing
   `app.agents.agent.Agent`.
2. Register it once in `app/main.py` via `agent_hub.register(...)`.
3. No other code needs to change.

Agents never register tools or bypass PermissionManager -- they execute
through the shared ToolOrchestrator pipeline.
"""

from __future__ import annotations

from typing import Optional

from app.agents.agent import Agent, AgentHub

# Direct imports of concrete agents (canonical homes).
from app.agents.agents_hub.browser_agent import BrowserAgent
from app.agents.agents_hub.coding_agent import CodingAgent
from app.agents.agents_hub.morning_digest_agent import MorningDigestAgent
from app.agents.agents_hub.research_agent import ResearchAgent
from app.agents.agents_hub.system_agent import SystemAgent

__all__ = [
    "Agent",
    "AgentHub",
    "BrowserAgent",
    "CodingAgent",
    "MorningDigestAgent",
    "ResearchAgent",
    "SystemAgent",
    "get_agent",
    "register_all",
]

# Imported lazily to avoid circular import issues and keep startup light.
_CODING_AGENT: Optional[type] = None
_BROWSER_AGENT: Optional[type] = None
_RESEARCH_AGENT: Optional[type] = None
_SYSTEM_AGENT: Optional[type] = None
_MORNING_DIGEST_AGENT: Optional[type] = None


def _coding_agent():
    global _CODING_AGENT
    if _CODING_AGENT is None:
        from app.agents.agents_hub.coding_agent import CodingAgent  # noqa: WPS433

        _CODING_AGENT = CodingAgent
    return _CODING_AGENT


def _browser_agent():
    global _BROWSER_AGENT
    if _BROWSER_AGENT is None:
        from app.agents.agents_hub.browser_agent import BrowserAgent  # noqa: WPS433

        _BROWSER_AGENT = BrowserAgent
    return _BROWSER_AGENT


def _research_agent():
    global _RESEARCH_AGENT
    if _RESEARCH_AGENT is None:
        from app.agents.agents_hub.research_agent import ResearchAgent  # noqa: WPS433

        _RESEARCH_AGENT = ResearchAgent
    return _RESEARCH_AGENT


def _system_agent():
    global _SYSTEM_AGENT
    if _SYSTEM_AGENT is None:
        from app.agents.agents_hub.system_agent import SystemAgent  # noqa: WPS433

        _SYSTEM_AGENT = SystemAgent
    return _SYSTEM_AGENT


def _morning_digest_agent():
    global _MORNING_DIGEST_AGENT
    if _MORNING_DIGEST_AGENT is None:
        from app.agents.agents_hub.morning_digest_agent import MorningDigestAgent  # noqa: WPS433

        _MORNING_DIGEST_AGENT = MorningDigestAgent
    return _MORNING_DIGEST_AGENT


def get_agent(agent_id: str) -> Optional[type]:
    """Return the agent class for *agent_id*, or None if unknown."""
    mapping = {
        "coding_agent": _coding_agent,
        "browser_agent": _browser_agent,
        "research_agent": _research_agent,
        "system_agent": _system_agent,
        "morning_digest_agent": _morning_digest_agent,
    }
    factory = mapping.get(str(agent_id))
    return factory() if factory is not None else None


def register_all(agent_hub: AgentHub, orchestrator, llm=None,
                 permission_manager=None, orchestration_controller=None,
                 enabled: bool = True,
                 per_agent_enabled: Optional[dict[str, bool]] = None) -> None:
    """Register every specialty agent with the hub (called once at startup).

    ``enabled`` is the default for all agents. ``per_agent_enabled`` overrides
    per agent id (e.g. from a preset config bundle).
    """
    from app.agents.agent import AgentHub as _AH  # noqa: F401  (type clarity)

    agent_classes = (
        _coding_agent(),
        _browser_agent(),
        _research_agent(),
        _system_agent(),
        _morning_digest_agent(),
    )

    for cls in agent_classes:
        agent_id = getattr(cls.manifest_for(), "id", None)
        is_enabled = bool(enabled)
        if per_agent_enabled and agent_id in per_agent_enabled:
            is_enabled = bool(per_agent_enabled[agent_id])
        agent_hub.register(
            cls(
                orchestrator,
                llm=llm,
                permission_manager=permission_manager,
                orchestration_controller=orchestration_controller,
                enabled=is_enabled,
            )
        )
