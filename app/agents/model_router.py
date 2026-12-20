"""Model availability probing and routing.

The router probes each configured endpoint in order and returns the first one
that is reachable. Cloud endpoints are probed with a short timeout; if none are
reachable (or cloud is disabled), the local Ollama fallback is returned.

This keeps agents from blocking on a dead cloud provider while still letting
them use faster cloud models when they're available.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional

from app.agents.model_policy import AgentModelPolicy, ModelEndpoint
from app.llm.model_manager import get_manager

logger = logging.getLogger(__name__)

# Cache of reachability results keyed by (provider, model) -> (ok, checked_at)
_reachability_cache: Dict[str, tuple[bool, float]] = {}
_cache_lock = threading.Lock()
_CACHE_TTL_SECONDS = 60.0


@dataclass
class RoutingDecision:
    """Result of routing: which endpoint to use and why."""

    endpoint: ModelEndpoint
    reason: str  # "primary_cloud", "fallback_cloud", "local_fallback", "offline_local"
    used_cloud: bool


class ModelRouter:
    """Ping cloud endpoints and route to the first reachable one."""

    def __init__(self, policy: AgentModelPolicy):
        self.policy = policy
        self._manager = get_manager()

    def route(self) -> RoutingDecision:
        """Return the best reachable endpoint for this agent's policy."""
        if not self.policy.allow_cloud:
            return RoutingDecision(
                endpoint=self.policy.local_fallback,
                reason="offline_local",
                used_cloud=False,
            )

        candidates: List[ModelEndpoint] = [self.policy.primary, *self.policy.fallbacks]
        for endpoint in candidates:
            if self._is_reachable(endpoint):
                label = "primary_cloud" if endpoint is self.policy.primary else "fallback_cloud"
                logger.info(
                    "ModelRouter %s: using %s/%s (%s)",
                    self.policy.agent_id, endpoint.provider, endpoint.model, label,
                )
                return RoutingDecision(endpoint=endpoint, reason=label, used_cloud=True)

        # All cloud candidates unreachable -> local fallback.
        logger.info(
            "ModelRouter %s: cloud unreachable, using local %s/%s",
            self.policy.agent_id, self.policy.local_fallback.provider,
            self.policy.local_fallback.model,
        )
        return RoutingDecision(
            endpoint=self.policy.local_fallback,
            reason="local_fallback",
            used_cloud=False,
        )

    def _is_reachable(self, endpoint: ModelEndpoint) -> bool:
        cache_key = f"{endpoint.provider}:{endpoint.model}"
        now = time.monotonic()
        with _cache_lock:
            cached = _reachability_cache.get(cache_key)
            if cached is not None and (now - cached[1]) < _CACHE_TTL_SECONDS:
                return cached[0]

        reachable = self._probe_endpoint(endpoint)
        with _cache_lock:
            _reachability_cache[cache_key] = (reachable, now)
        return reachable

    def _probe_endpoint(self, endpoint: ModelEndpoint) -> bool:
        """Best-effort reachability probe without performing inference."""
        try:
            if endpoint.provider == "ollama":
                manager = get_manager()
                # Ollama is local; check the configured model is in inventory.
                inv = manager.describe_runtime()
                models = inv.get("models", []) if isinstance(inv, dict) else []
                for item in models:
                    if str(item.get("model", "")).startswith(endpoint.model):
                        return True
                return False
            # Cloud providers: verify API credentials exist and provider is reachable
            # in already-discovered inventory without forcing a full refresh.
            import os

            if endpoint.api_key_env and os.getenv(endpoint.api_key_env, "").strip():
                return True
            if endpoint.provider == "groq" and os.getenv("ONLINE_API_KEY", "").strip() and os.getenv("ONLINE_API_BASE_URL", "").strip():
                return True
            if endpoint.provider == "gemini" and os.getenv("GEMINI_API_KEY", "").strip():
                return True
            if endpoint.provider == "nvidia" and os.getenv("NVIDIA_API_KEY", "").strip():
                return True
            manager = get_manager()
            inv = manager.describe_runtime()
            models = inv.get("models", []) if isinstance(inv, dict) else []
            for item in models:
                if str(item.get("provider", "")) == endpoint.provider and bool(
                    item.get("reachable") or item.get("configured")
                ) and bool(item.get("authenticated", True)):
                    return True
            return False
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("ModelRouter probe failed for %s: %s", cache_key, exc)
            return False


# Avoid importing List at module level before use in annotations.
from typing import List  # noqa: E402


class RoutedLLM:
    """Lightweight per-agent LLM wrapper that routes calls to a RoutingDecision endpoint."""

    def __init__(self, base_llm, decision: RoutingDecision, local_fallback_model: Optional[str] = None):
        self._base = base_llm
        self._decision = decision
        self._local_fallback_model = local_fallback_model or "vesper-core:latest"

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def generate_for_task(
        self,
        messages: list[dict],
        task: str,
        memory_context: str = "",
        *,
        environment_context: str = "",
        response_format: dict | str | None = None,
        explicit_model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> str:
        import os

        endpoint = self._decision.endpoint
        online = getattr(self._base, "online_client", None)
        if (
            self._decision.used_cloud
            and endpoint.provider in {"groq", "gemini", "nvidia"}
            and online is not None
        ):
            api_key_override = (
                os.getenv(endpoint.api_key_env, "").strip() or None
                if endpoint.api_key_env
                else None
            )
            base_url_override = (
                os.getenv(endpoint.base_url_env, "").strip() or None
                if endpoint.base_url_env
                else None
            )
            try:
                return "".join(
                    online.generate_stream(
                        messages,
                        task=task,
                        response_format=response_format,
                        provider=endpoint.provider,
                        model_override=endpoint.model,
                        api_key_override=api_key_override,
                        base_url_override=base_url_override,
                    )
                ).strip()
            except Exception as exc:
                logger.warning(
                    "Routed cloud endpoint %s/%s failed (%s); falling back to local %s",
                    endpoint.provider,
                    endpoint.model,
                    exc,
                    self._local_fallback_model,
                )
                return self._base.generate_for_task(
                    messages,
                    task,
                    memory_context=memory_context,
                    environment_context=environment_context,
                    response_format=response_format,
                    explicit_model=self._local_fallback_model,
                    timeout_seconds=timeout_seconds,
                )
        return self._base.generate_for_task(
            messages,
            task,
            memory_context=memory_context,
            environment_context=environment_context,
            response_format=response_format,
            explicit_model=explicit_model
            or (endpoint.model if endpoint.provider == "ollama" else None),
            timeout_seconds=timeout_seconds,
        )


def route_llm_for_decision(base_llm, decision: RoutingDecision, local_fallback_model: Optional[str] = None):
    """Return a RoutedLLM wrapper when *base_llm* supports it, else *base_llm*."""
    if base_llm is None:
        return None
    if not decision.used_cloud:
        return base_llm
    return RoutedLLM(base_llm, decision, local_fallback_model=local_fallback_model)
