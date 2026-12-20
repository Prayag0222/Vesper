"""Per-agent model routing policy.

Each specialist agent declares which model/provider it prefers for its work,
plus an ordered list of fallbacks. If the primary cloud provider/model is
unavailable, the router transparently falls back through the list until it
reaches the local Ollama model, so agents never hard-stop because of a
provider outage.

All model selection is host-configured here -- the model never chooses itself.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class ModelEndpoint:
    """A single model endpoint the router may try."""

    provider: str  # "ollama", "groq", "gemini", "openai"
    model: str
    # When True, this endpoint is used for reasoning-heavy agentic work.
    reasoning: bool = False
    # When True, this endpoint is used for fast multipurpose chat.
    fast: bool = False
    # When True, this endpoint is used for code generation/editing.
    coding: bool = False
    # When True, this endpoint is used for search/browsing tasks.
    search: bool = False
    # Optional .env variable names for per-agent credentials (never store secrets here).
    api_key_env: Optional[str] = None
    base_url_env: Optional[str] = None


@dataclass(frozen=True)
class AgentModelPolicy:
    """Routing policy for one agent.

    ``primary`` is the first endpoint tried. ``fallbacks`` are tried in order
    if the primary is unreachable. ``local_fallback`` is the terminal Ollama
    endpoint that is always available locally.
    """

    agent_id: str
    primary: ModelEndpoint
    fallbacks: List[ModelEndpoint] = field(default_factory=list)
    local_fallback: ModelEndpoint = field(
        default_factory=lambda: ModelEndpoint(
            provider="ollama", model="edith:latest", reasoning=True
        )
    )
    # When True, cloud endpoints are tried before local. When False, only
    # local Ollama is used (offline-only mode).
    allow_cloud: bool = False
    # Maximum seconds to wait probing a cloud endpoint before falling back.
    probe_timeout_seconds: float = 4.0


# ---------------------------------------------------------------------------
# Default per-agent policies
# ---------------------------------------------------------------------------

DEFAULT_AGENT_MODEL_POLICIES = {
    "coding_agent": AgentModelPolicy(
        agent_id="coding_agent",
        primary=ModelEndpoint(
            provider="groq", model="llama-3.3-70b-versatile", coding=True, reasoning=True
        ),
        fallbacks=[
            ModelEndpoint(provider="nvidia", model="qwen/qwen4-35b-a3b", coding=True, reasoning=True),
            ModelEndpoint(provider="gemini", model="gemini-3.1-flash-lite", coding=True, reasoning=True),
            ModelEndpoint(provider="ollama", model="vesper-core:latest", coding=True, reasoning=True),
        ],
        local_fallback=ModelEndpoint(provider="ollama", model="edith:latest", coding=True, reasoning=True),
        allow_cloud=True,
        probe_timeout_seconds=5.0,
    ),
    "browser_agent": AgentModelPolicy(
        agent_id="browser_agent",
        primary=ModelEndpoint(
            provider="groq", model="openai/gpt-oss-120b", search=True, fast=True
        ),
        fallbacks=[
            ModelEndpoint(provider="nvidia", model="qwen/qwen4-35b-a3b", search=True),
            ModelEndpoint(provider="gemini", model="gemini-3.1-flash-lite", search=True),
            ModelEndpoint(provider="ollama", model="vesper-core:latest", search=True),
        ],
        local_fallback=ModelEndpoint(provider="ollama", model="vesper-core:latest", search=True),
        allow_cloud=True,
        probe_timeout_seconds=5.0,
    ),
    "research_agent": AgentModelPolicy(
        agent_id="research_agent",
        primary=ModelEndpoint(
            provider="groq", model="llama-3.3-70b-versatile", reasoning=True, search=True
        ),
        fallbacks=[
            ModelEndpoint(provider="nvidia", model="qwen/qwen4-35b-a3b", reasoning=True, search=True),
            ModelEndpoint(provider="gemini", model="gemini-3.1-flash-lite", reasoning=True, search=True),
            ModelEndpoint(provider="ollama", model="vesper-core:latest", reasoning=True, search=True),
        ],
        local_fallback=ModelEndpoint(provider="ollama", model="edith:latest", reasoning=True, search=True),
        allow_cloud=True,
        probe_timeout_seconds=6.0,
    ),
    "system_agent": AgentModelPolicy(
        agent_id="system_agent",
        primary=ModelEndpoint(
            provider="ollama", model="edith:latest", reasoning=True
        ),
        fallbacks=[],
        local_fallback=ModelEndpoint(provider="ollama", model="edith:latest", reasoning=True),
        allow_cloud=False,
        probe_timeout_seconds=3.0,
    ),
    "morning_digest_agent": AgentModelPolicy(
        agent_id="morning_digest_agent",
        primary=ModelEndpoint(
            provider="groq", model="openai/gpt-oss-120b", fast=True
        ),
        fallbacks=[
            ModelEndpoint(provider="gemini", model="gemini-3.1-flash-lite", fast=True),
            ModelEndpoint(provider="ollama", model="vesper-core:latest", fast=True),
        ],
        local_fallback=ModelEndpoint(provider="ollama", model="vesper-core:latest", fast=True),
        allow_cloud=True,
        probe_timeout_seconds=4.0,
    ),
}


def get_policy(agent_id: str) -> AgentModelPolicy:
    """Return the routing policy for *agent_id*, honoring .env overrides."""
    base = DEFAULT_AGENT_MODEL_POLICIES.get(
        agent_id,
        AgentModelPolicy(
            agent_id=agent_id,
            primary=ModelEndpoint(provider="ollama", model="vesper-core:latest", reasoning=True),
            local_fallback=ModelEndpoint(provider="ollama", model="vesper-core:latest", reasoning=True),
            allow_cloud=False,
        ),
    )
    prefix = f"AGENT_{agent_id.removesuffix('_agent').upper()}"
    env_provider = os.getenv(f"{prefix}_PROVIDER", "").strip().lower()
    env_model = os.getenv(f"{prefix}_MODEL", "").strip()
    env_cloud = os.getenv(f"{prefix}_ALLOW_CLOUD", "").strip().lower()
    api_key_env = f"{prefix}_API_KEY"
    base_url_env = f"{prefix}_BASE_URL"
    has_key_override = bool(os.getenv(api_key_env, "").strip())
    has_url_override = bool(os.getenv(base_url_env, "").strip())
    default_local_model = os.getenv("OLLAMA_MODEL", "vesper-core:latest").strip() or "vesper-core:latest"
    local_fallback = ModelEndpoint(
        provider="ollama",
        model=default_local_model,
        reasoning=base.local_fallback.reasoning,
        fast=base.local_fallback.fast,
        coding=base.local_fallback.coding,
        search=base.local_fallback.search,
    )
    if not (env_provider or env_model or env_cloud or has_key_override or has_url_override):
        return AgentModelPolicy(
            agent_id=base.agent_id,
            primary=base.primary,
            fallbacks=list(base.fallbacks),
            local_fallback=local_fallback,
            allow_cloud=base.allow_cloud,
            probe_timeout_seconds=base.probe_timeout_seconds,
        )
    allow_cloud = base.allow_cloud
    if env_cloud in {"1", "true", "yes", "on"}:
        allow_cloud = True
    elif env_cloud in {"0", "false", "no", "off"}:
        allow_cloud = False
    elif env_provider in {"groq", "gemini"}:
        allow_cloud = True
    primary = ModelEndpoint(
        provider=env_provider or base.primary.provider,
        model=env_model or base.primary.model,
        reasoning=base.primary.reasoning,
        fast=base.primary.fast,
        coding=base.primary.coding,
        search=base.primary.search,
        api_key_env=api_key_env if has_key_override else None,
        base_url_env=base_url_env if has_url_override else None,
    )
    return AgentModelPolicy(
        agent_id=base.agent_id,
        primary=primary,
        fallbacks=list(base.fallbacks),
        local_fallback=local_fallback,
        allow_cloud=allow_cloud,
        probe_timeout_seconds=base.probe_timeout_seconds,
    )
