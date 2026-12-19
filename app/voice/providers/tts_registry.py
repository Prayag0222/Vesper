"""
TTS provider registry for VESPER.

Operators use this to add, remove, enable, disable, select, and test TTS
providers without editing protected Core code. Provider agnostic: any object
satisfying :class:`app.voice.providers.tts_contracts.TTSProvider` can be
registered.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from app.voice.providers.routing import HybridVoiceRouter, RoutingDecision
from app.voice.providers.tts_contracts import TTSCapabilities, TTSProvider

logger = logging.getLogger(__name__)


class ProviderNotFoundError(KeyError):
    """Raised when a requested provider name is not registered."""


class ProviderNotEnabledError(RuntimeError):
    """Raised when the selected provider is disabled."""


class NoProviderSelectedError(RuntimeError):
    """Raised when no provider is selected and synthesis is requested."""


class TTSProviderRegistry:
    """Thread-safe registry of TTS providers."""

    def __init__(self, router: Optional[HybridVoiceRouter] = None) -> None:
        self._providers: Dict[str, TTSProvider] = {}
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
        provider: TTSProvider,
        *,
        enabled: bool = True,
        select_if_none: bool = True,
    ) -> None:
        """Register *provider* under ``provider.name``."""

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
                    f"TTS provider '{name}' is not registered"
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
        """Disable a registered provider."""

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
                f"TTS provider '{name}' is not enabled"
            )
        with self._lock:
            self._selected = name

    def selected(self) -> Optional[TTSProvider]:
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
    # Synthesis (delegates to the selected provider)
    # ---------------------------------------------------------------

    def synthesize(
        self,
        text: str,
    ) -> Iterable[Tuple[np.ndarray, int]]:
        """Synthesize *text* using the currently selected provider."""

        provider = self.selected()
        if provider is None:
            raise NoProviderSelectedError(
                "No TTS provider is selected. Register and select a provider "
                "first."
            )
        return provider.synthesize(text)

    def synthesize_with_fallback(
        self,
        text: str,
        *,
        language: Optional[str] = None,
    ) -> Iterable[Tuple[np.ndarray, int]]:
        """Synthesize *text* using policy routing (if set) with bounded fallback."""

        with self._lock:
            router = self._router
            providers = dict(self._providers)
            enabled = dict(self._enabled)
            selected_name = self._selected

        if router is not None:
            candidates = router.rank_tts_candidates(
                providers,
                enabled,
                selected_name=selected_name,
                text=text,
                language=language,
            )
            if not candidates:
                raise NoProviderSelectedError(
                    "No eligible TTS provider is available under routing "
                    f"policy '{router.policy.mode}'."
                )
            first_exc: Optional[Exception] = None
            for idx, (provider, eff_lang, health) in enumerate(candidates):
                yielded_any = False
                decision = router.build_decision(
                    kind="tts",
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
                try:
                    for chunk in provider.synthesize(text):
                        if not yielded_any:
                            self.last_decision = decision
                        yielded_any = True
                        yield chunk
                    if not yielded_any:
                        self.last_decision = decision
                    return
                except Exception as exc:
                    if yielded_any:
                        raise
                    if first_exc is None:
                        first_exc = exc
                    logger.warning(
                        "TTS provider '%s' failed before audio output (%s); "
                        "trying next routed candidate",
                        provider.name,
                        exc,
                    )
            assert first_exc is not None
            raise first_exc

        provider = self.selected()
        if provider is None:
            raise NoProviderSelectedError(
                "No TTS provider is selected. Register and select a provider "
                "first."
            )

        yielded_any = False
        try:
            for chunk in provider.synthesize(text):
                if not yielded_any:
                    self.last_decision = RoutingDecision(
                        kind="tts",
                        provider=provider.name,
                        model=provider.name,
                        voice=str(getattr(provider.capabilities, "voice_name", "") or ""),
                        language=language or "en",
                        mode="direct",
                        offline=bool(provider.capabilities.offline),
                        fallback_used=False,
                        reason="selected",
                    )
                yielded_any = True
                yield chunk
            return
        except Exception as primary_exc:
            if yielded_any:
                raise
            logger.warning(
                "TTS provider '%s' failed before audio output (%s); "
                "attempting offline fallback",
                provider.name,
                primary_exc,
            )
            with self._lock:
                candidates = [
                    p
                    for name, p in self._providers.items()
                    if name != provider.name
                    and self._enabled.get(name, False)
                    and p.capabilities.offline
                ]
            for fallback in candidates:
                if not fallback.is_available():
                    continue
                fb_yielded = False
                try:
                    for chunk in fallback.synthesize(text):
                        if not fb_yielded:
                            self.last_decision = RoutingDecision(
                                kind="tts",
                                provider=fallback.name,
                                model=fallback.name,
                                voice=str(
                                    getattr(fallback.capabilities, "voice_name", "")
                                    or ""
                                ),
                                language=language or "en",
                                mode="direct",
                                offline=True,
                                fallback_used=True,
                                reason=f"fallback_after_{provider.name}",
                            )
                        fb_yielded = True
                        yield chunk
                    return
                except Exception as fb_exc:
                    logger.warning(
                        "TTS fallback provider '%s' failed (%s)",
                        fallback.name,
                        fb_exc,
                    )
                    if fb_yielded:
                        raise
            raise primary_exc

    def close_all(self) -> None:
        """Close all registered providers."""

        with self._lock:
            providers = list(self._providers.values())
        for provider in providers:
            try:
                provider.close()
            except Exception:
                logger.exception(
                    "Failed to close TTS provider '%s'", provider.name
                )

    # ---------------------------------------------------------------
    # Internal
    # ---------------------------------------------------------------

    def _require_registered(self, name: str) -> None:
        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(
                    f"TTS provider '{name}' is not registered"
                )
