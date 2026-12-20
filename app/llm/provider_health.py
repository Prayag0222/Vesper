"""Provider Health Monitor — self-healing for VESPER (Phase 6).

Tracks provider (LLM/STT/TTS) health from real inference results and tool
execution outcomes. On repeated failures, it reports degradation and offers
bounded auto-failover to an alternative provider — only when explicitly opted
in. Never silently switches the active model (fail-closed per safety rules).

Design rules:
  * Observe-only by default: health is tracked and reported, never acted on
    without explicit opt-in.
  * Bounded retries: max 2 attempts per failing call, then fall back or report.
  * Fail-closed: if no healthy alternative exists, the active provider stays
    and the error is surfaced honestly to the user.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

_MAX_FAILURE_WINDOW_SECONDS = 300.0  # failure window for health scoring
_MAX_RETRIES = 2  # bounded retries per failing call


@dataclass
class ProviderHealth:
    """Health snapshot for a single provider."""

    provider: str
    model: str
    consecutive_failures: int = 0
    last_failure_at: Optional[float] = None
    last_success_at: Optional[float] = None
    total_requests: int = 0
    total_failures: int = 0
    is_healthy: bool = True
    last_error: Optional[str] = None

    @property
    def failure_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.total_failures / self.total_requests

    @property
    def needs_attention(self) -> bool:
        return self.consecutive_failures >= 2 or self.failure_rate > 0.5


class ProviderHealthMonitor:
    """Tracks provider health and recommends bounded failover."""

    def __init__(self, *, auto_failover: bool = False):
        self.auto_failover = auto_failover
        self._lock = threading.RLock()
        self._health: dict[str, ProviderHealth] = {}

    # -- observation ---------------------------------------------------------

    def record_success(self, provider: str, model: str) -> None:
        key = f"{provider}:{model}"
        with self._lock:
            h = self._health.setdefault(
                key, ProviderHealth(provider=provider, model=model)
            )
            h.total_requests += 1
            h.last_success_at = time.time()
            # Recover gradually: one success halves consecutive failures.
            if h.consecutive_failures > 0:
                h.consecutive_failures = max(0, h.consecutive_failures - 1)
            h.is_healthy = h.consecutive_failures < 2

    def record_failure(
        self, provider: str, model: str, error: Optional[str] = None
    ) -> None:
        key = f"{provider}:{model}"
        with self._lock:
            h = self._health.setdefault(
                key, ProviderHealth(provider=provider, model=model)
            )
            h.total_requests += 1
            h.total_failures += 1
            h.consecutive_failures += 1
            h.last_failure_at = time.time()
            h.last_error = error
            h.is_healthy = h.consecutive_failures < 2
            logger.warning(
                "ProviderHealth %s/%s failure #%d: %s",
                provider, model, h.consecutive_failures, error or "unknown",
            )

    def get_health(self, provider: str, model: str) -> ProviderHealth:
        key = f"{provider}:{model}"
        with self._lock:
            return self._health.get(
                key, ProviderHealth(provider=provider, model=model)
            )

    def list_unhealthy(self) -> list[ProviderHealth]:
        with self._lock:
            return [h for h in self._health.values() if h.needs_attention]

    # -- failover ------------------------------------------------------------

    def should_failover(self, provider: str, model: str) -> bool:
        """Return True if this provider has failed enough to warrant failover.

        Only meaningful when auto_failover is enabled; otherwise callers
        should treat this as a recommendation to surface to the user.
        """
        if not self.auto_failover:
            return False
        h = self.get_health(provider, model)
        return h.consecutive_failures >= _MAX_RETRIES

    def retry_count_for(self, provider: str, model: str) -> int:
        """Bounded retry count for a failing call (0, 1, or _MAX_RETRIES)."""
        h = self.get_health(provider, model)
        if h.consecutive_failures >= _MAX_RETRIES:
            return _MAX_RETRIES
        return max(0, _MAX_RETRIES - h.consecutive_failures)

    def report(self) -> dict:
        """Return a structured health report for logging/UI display."""
        with self._lock:
            return {
                "auto_failover": self.auto_failover,
                "providers": {
                    key: {
                        "provider": h.provider,
                        "model": h.model,
                        "consecutive_failures": h.consecutive_failures,
                        "failure_rate": round(h.failure_rate, 2),
                        "is_healthy": h.is_healthy,
                        "last_error": h.last_error,
                        "last_success_at": h.last_success_at,
                        "last_failure_at": h.last_failure_at,
                    }
                    for key, h in self._health.items()
                },
                "unhealthy": [
                    h.provider + "/" + h.model for h in self.list_unhealthy()
                ],
            }


# Module-level default
_default_monitor: Optional[ProviderHealthMonitor] = None


def default_provider_health_monitor(
    *, auto_failover: bool = False
) -> ProviderHealthMonitor:
    global _default_monitor
    if _default_monitor is None:
        _default_monitor = ProviderHealthMonitor(auto_failover=auto_failover)
    return _default_monitor
