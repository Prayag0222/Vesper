"""
STT provider registry for VESPER.

Operators use this to add, remove, enable, disable, select, and test STT
providers without editing protected Core code. The registry is provider
agnostic: any object satisfying
:class:`app.voice.providers.contracts.STTProvider` can be registered.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from app.voice.providers.contracts import STTCapabilities, STTProvider
from app.voice.providers.routing import HybridVoiceRouter, RoutingDecision

logger = logging.getLogger(__name__)


class ProviderNotFoundError(KeyError):
    """Raised when a requested provider name is not registered."""


class ProviderNotEnabledError(RuntimeError):
    """Raised when the selected provider is disabled."""


class NoProviderSelectedError(RuntimeError):
    """Raised when no provider is selected and transcription is requested."""


class STTProviderRegistry:
    """Thread-safe registry of STT providers."""

    def __init__(self, router: Optional[HybridVoiceRouter] = None) -> None:
        self._providers: Dict[str, STTProvider] = {}
        self._enabled: Dict[str, bool] = {}
        self._selected: Optional[str] = None
        self._router: Optional[HybridVoiceRouter] = router
        self.last_decision: Optional[RoutingDecision] = None
        self._lock = threading.RLock()

    @property
    def router(self) -> Optional[HybridVoiceRouter]:
        return self._router

    def set_router(self, router: Optional[HybridVoiceRouter]) -> None:
        with self._lock:
            self._router = router

    # ---------------------------------------------------------------
    # Registration
    # ---------------------------------------------------------------

    def register(
        self,
        provider: STTProvider,
        *,
        enabled: bool = True,
        select_if_none: bool = True,
    ) -> None:
        """Register *provider* under ``provider.name``.

        If no provider is selected yet and ``select_if_none`` is true, the
        newly registered provider becomes the selected one.
        """

        name = provider.name
        with self._lock:
            self._providers[name] = provider
            self._enabled[name] = bool(enabled)
            if select_if_none and self._selected is None:
                self._selected = name

    def unregister(self, name: str) -> None:
        """Remove *name* from the registry."""

        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(
                    f"STT provider '{name}' is not registered"
                )
            self._providers.pop(name, None)
            self._enabled.pop(name, None)
            if self._selected == name:
                self._selected = next(iter(self._providers), None)

    # ---------------------------------------------------------------
    # Enable / disable
    # ---------------------------------------------------------------

    def enable(self, name: str) -> None:
        """Enable a registered provider."""

        self._require_registered(name)
        with self._lock:
            self._enabled[name] = True

    def disable(self, name: str) -> None:
        """Disable a registered provider.

        If it was selected, selection falls back to another enabled provider
        (or clears if none remain enabled).
        """

        self._require_registered(name)
        with self._lock:
            self._enabled[name] = False
            if self._selected == name:
                self._selected = next(
                    (n for n, e in self._enabled.items() if e), None
                )

    # ---------------------------------------------------------------
    # Selection
    # ---------------------------------------------------------------

    def select(self, name: str) -> None:
        """Select *name* as the active provider. Fails if not enabled."""

        self._require_registered(name)
        if not self._enabled.get(name, False):
            raise ProviderNotEnabledError(
                f"STT provider '{name}' is not enabled"
            )
        with self._lock:
            self._selected = name

    def selected(self) -> Optional[STTProvider]:
        """Return the currently selected provider, or None."""

        with self._lock:
            name = self._selected
            if name is None:
                return None
            return self._providers.get(name)

    def selected_name(self) -> Optional[str]:
        """Return the name of the selected provider, or None."""

        with self._lock:
            return self._selected

    # ---------------------------------------------------------------
    # Listing / introspection
    # ---------------------------------------------------------------

    def list(self) -> List[Dict[str, Any]]:
        """Return one descriptor per registered provider."""

        with self._lock:
            selected = self._selected
            providers = dict(self._providers)
            enabled = dict(self._enabled)

        return [
            {
                "name": name,
                "enabled": enabled.get(name, False),
                "selected": name == selected,
                "available": providers[name].is_available(),
                "capabilities": asdict(providers[name].capabilities),
            }
            for name in providers
        ]

    # ---------------------------------------------------------------
    # Health
    # ---------------------------------------------------------------

    def health_check_all(self) -> Dict[str, Dict[str, Any]]:
        """Run a health check on every registered provider."""

        with self._lock:
            providers = dict(self._providers)

        return {
            name: provider.health_check() for name, provider in providers.items()
        }

    # ---------------------------------------------------------------
    # Transcription (delegates to the selected provider)
    # ---------------------------------------------------------------

    def transcribe(
        self,
        audio,
        *,
        language: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> dict:
        """Transcribe using the policy router (if set) or selected provider."""

        with self._lock:
            router = self._router
            providers = dict(self._providers)
            enabled = dict(self._enabled)
            selected_name = self._selected

        if router is None:
            provider = self.selected()
            if provider is None:
                raise NoProviderSelectedError(
                    "No STT provider is selected. Register and select a "
                    "provider first."
                )
            result = provider.transcribe(audio, language=language, mode=mode)
            decision = RoutingDecision(
                kind="stt",
                provider=provider.name,
                model=str(getattr(provider.capabilities, "model_name", "") or provider.name),
                voice="",
                language=language or "mixed",
                mode="direct",
                offline=bool(provider.capabilities.offline),
                fallback_used=False,
                reason="selected",
            )
            self.last_decision = decision
            if isinstance(result, dict):
                out = dict(result)
                out.setdefault("routing", decision.to_dict())
                return out
            return result

        candidates = router.rank_stt_candidates(
            providers,
            enabled,
            selected_name=selected_name,
            language=language,
        )
        if not candidates:
            raise NoProviderSelectedError(
                "No eligible STT provider is available under routing policy "
                f"'{router.policy.mode}'."
            )

        last_exc: Optional[Exception] = None
        for idx, (provider, eff_lang, health) in enumerate(candidates):
            try:
                result = provider.transcribe(audio, language=language, mode=mode)
                decision = router.build_decision(
                    kind="stt",
                    provider=provider,
                    language=eff_lang,
                    health=health,
                    fallback_used=idx > 0,
                    reason=(
                        "routed"
                        if idx == 0
                        else f"fallback_after_{candidates[0][0].name}"
                    ),
                )
                self.last_decision = decision
                if isinstance(result, dict):
                    out = dict(result)
                    out["routing"] = decision.to_dict()
                    return out
                return result
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "STT provider '%s' failed (%s); trying next candidate",
                    provider.name,
                    exc,
                )

        assert last_exc is not None
        raise last_exc

    def close_all(self) -> None:
        """Close all registered providers."""

        with self._lock:
            providers = list(self._providers.values())
        for provider in providers:
            try:
                provider.close()
            except Exception:
                pass

    # ---------------------------------------------------------------
    # Internal
    # ---------------------------------------------------------------

    def _require_registered(self, name: str) -> None:
        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(
                    f"STT provider '{name}' is not registered"
                )
