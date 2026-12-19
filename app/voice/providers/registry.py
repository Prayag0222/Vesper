"""
Voice provider registries and default production factories for VESPER.

Contains:
- :class:`BaseProviderRegistry` and shared exceptions
- :class:`STTProviderRegistry`
- :class:`TTSProviderRegistry`
- :func:`build_default_stt_registry` and :func:`build_default_tts_registry`
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Generic, Iterable, List, Optional, Tuple, TypeVar

import numpy as np

from app.core.config import settings
from app.voice.providers.adapters import (
    EdgeTTSProvider,
    IndicTranscribeProvider,
    PiperProvider,
    PocketHindiProvider,
)
from app.voice.providers.contracts import (
    STTCapabilities,
    STTProvider,
    TTSCapabilities,
    TTSProvider,
)
from app.voice.providers.routing import (
    HybridVoiceRouter,
    RoutingDecision,
    VoiceRoutingMode,
    VoiceRoutingPolicy,
)
logger = logging.getLogger(__name__)

TProvider = TypeVar("TProvider")

DEFAULT_ENGLISH_PIPER_PATH = Path(r"D:\Edith\en_US-lessac-medium.onnx")
DEFAULT_HINDI_PIPER_PATH = Path(
    r"D:\Edith\models\tts\hindi\hi_IN-priyamvada-medium.onnx"
)


class ProviderNotFoundError(KeyError):
    """Raised when a requested provider name is not registered."""


class ProviderNotEnabledError(RuntimeError):
    """Raised when the selected provider is disabled."""


class NoProviderSelectedError(RuntimeError):
    """Raised when no provider is selected and an operation is requested."""


class BaseProviderRegistry(Generic[TProvider]):
    """Thread-safe base registry for voice providers."""

    _provider_kind: str = "Voice"

    def __init__(self, router: Optional[HybridVoiceRouter] = None) -> None:
        self._providers: Dict[str, TProvider] = {}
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

    def register(
        self,
        provider: TProvider,
        *,
        enabled: bool = True,
        select_if_none: bool = True,
    ) -> None:
        """Register *provider* under ``provider.name``."""

        name = provider.name  # type: ignore[attr-defined]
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
                    f"{self._provider_kind} provider '{name}' is not registered"
                )
            self._providers.pop(name, None)
            self._enabled.pop(name, None)
            if self._selected == name:
                self._selected = next(iter(self._providers), None)

    def enable(self, name: str) -> None:
        """Enable a registered provider."""

        self._require_registered(name)
        with self._lock:
            self._enabled[name] = True

    def disable(self, name: str) -> None:
        """Disable a registered provider, falling back if it was selected."""

        self._require_registered(name)
        with self._lock:
            self._enabled[name] = False
            if self._selected == name:
                self._selected = next(
                    (n for n, e in self._enabled.items() if e), None
                )

    def select(self, name: str) -> None:
        """Select *name* as the active provider. Fails if not enabled."""

        self._require_registered(name)
        if not self._enabled.get(name, False):
            raise ProviderNotEnabledError(
                f"{self._provider_kind} provider '{name}' is not enabled"
            )
        with self._lock:
            self._selected = name

    def selected(self) -> Optional[TProvider]:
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
                "available": providers[name].is_available(),  # type: ignore[attr-defined]
                "capabilities": asdict(providers[name].capabilities),  # type: ignore[attr-defined]
            }
            for name in providers
        ]

    def health_check_all(self) -> Dict[str, Dict[str, Any]]:
        """Run a health check on every registered provider."""

        with self._lock:
            providers = dict(self._providers)

        return {
            name: provider.health_check()  # type: ignore[attr-defined]
            for name, provider in providers.items()
        }

    def close_all(self) -> None:
        """Close all registered providers."""

        with self._lock:
            providers = list(self._providers.values())
        for provider in providers:
            try:
                provider.close()  # type: ignore[attr-defined]
            except Exception:
                logger.exception(
                    "Failed to close %s provider '%s'",
                    self._provider_kind,
                    getattr(provider, "name", "<unknown>"),
                )

    def _require_registered(self, name: str) -> None:
        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(
                    f"{self._provider_kind} provider '{name}' is not registered"
                )


class STTProviderRegistry(BaseProviderRegistry[STTProvider]):
    """Thread-safe registry of STT providers."""

    _provider_kind = "STT"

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


class TTSProviderRegistry(BaseProviderRegistry[TTSProvider]):
    """Thread-safe registry of TTS providers."""

    _provider_kind = "TTS"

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


# ---------------------------------------------------------------------------
# Default Production Factories
# ---------------------------------------------------------------------------


def build_default_stt_registry(
    *,
    policy: Optional[VoiceRoutingPolicy] = None,
) -> STTProviderRegistry:
    """Create the production STT registry with Indic-Transcribe-Flex."""

    effective_policy = policy or VoiceRoutingPolicy.from_settings()
    registry = STTProviderRegistry(router=HybridVoiceRouter(effective_policy))
    registry.register(IndicTranscribeProvider(), enabled=True, select_if_none=True)
    return registry


def build_default_tts_registry(
    *,
    english_voice_path: Optional[str | Path] = None,
    hindi_voice_path: Optional[str | Path] = None,
    policy: Optional[VoiceRoutingPolicy] = None,
) -> TTSProviderRegistry:
    """Create the production TTS registry with Piper, Pocket Hindi, and Edge TTS."""

    effective_policy = policy or VoiceRoutingPolicy.from_settings()
    registry = TTSProviderRegistry(router=HybridVoiceRouter(effective_policy))

    en_path = Path(english_voice_path or DEFAULT_ENGLISH_PIPER_PATH)
    hi_path = Path(hindi_voice_path or DEFAULT_HINDI_PIPER_PATH)

    if en_path.is_file():
        registry.register(
            PiperProvider("piper-en", en_path, language="en"),
            enabled=True,
            select_if_none=True,
        )
    else:
        logger.warning("Default English Piper model not found at %s", en_path)

    if hi_path.is_file():
        registry.register(
            PiperProvider("piper-hi", hi_path, language="hi"),
            enabled=True,
            select_if_none=True,
        )
    else:
        logger.warning("Default Hindi Piper model not found at %s", hi_path)

    registry.register(
        PocketHindiProvider(),
        enabled=True,
        select_if_none=False,
    )

    online_enabled = bool(settings.HYBRID_TTS_ONLINE_ENABLED)
    registry.register(
        EdgeTTSProvider(),
        enabled=online_enabled,
        select_if_none=False,
    )
    if online_enabled and effective_policy.mode == VoiceRoutingMode.CLOUD_ALLOWED:
        registry.select("edge-tts")

    return registry
