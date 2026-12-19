"""
Shared configuration-driven routing policy for STT and TTS providers.

Selects providers by routing mode (``offline-only``, ``local-preferred``,
``cloud-allowed``), language and capability compatibility, availability,
health, and configured priority without coupling STT and TTS adapters.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)


class VoiceRoutingMode:
    """Supported hybrid voice routing modes."""

    OFFLINE_ONLY = "offline-only"
    LOCAL_PREFERRED = "local-preferred"
    CLOUD_ALLOWED = "cloud-allowed"

    ALL = frozenset({OFFLINE_ONLY, LOCAL_PREFERRED, CLOUD_ALLOWED})


@dataclass(frozen=True)
class VoiceRoutingPolicy:
    """Configuration-driven routing policy shared across STT and TTS."""

    mode: str = VoiceRoutingMode.LOCAL_PREFERRED
    allow_cloud_fallback: bool = False
    preferred_stt_provider: Optional[str] = None
    preferred_tts_provider: Optional[str] = None
    stt_priority: tuple[str, ...] = field(default_factory=tuple)
    tts_priority: tuple[str, ...] = field(default_factory=tuple)
    preferred_language: Optional[str] = None

    def __post_init__(self) -> None:
        normalized = (self.mode or "").strip().lower()
        if normalized not in VoiceRoutingMode.ALL:
            raise ValueError(
                f"Invalid voice routing mode '{self.mode}'. "
                f"Expected one of: {sorted(VoiceRoutingMode.ALL)}"
            )
        object.__setattr__(self, "mode", normalized)

    @classmethod
    def from_settings(cls) -> "VoiceRoutingPolicy":
        """Build a routing policy from ``app.core.config.settings``."""

        raw_mode = (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower()
        if raw_mode not in VoiceRoutingMode.ALL:
            logger.warning(
                "Unknown VOICE_ROUTING_MODE '%s'; defaulting to '%s'",
                raw_mode,
                VoiceRoutingMode.LOCAL_PREFERRED,
            )
            raw_mode = VoiceRoutingMode.LOCAL_PREFERRED

        def _split_csv(value: str) -> tuple[str, ...]:
            return tuple(p.strip() for p in (value or "").split(",") if p.strip())

        return cls(
            mode=raw_mode,
            allow_cloud_fallback=bool(
                getattr(settings, "VOICE_ALLOW_CLOUD_FALLBACK", False)
            ),
            preferred_stt_provider=(
                getattr(settings, "VOICE_PREFERRED_STT_PROVIDER", "") or None
            ),
            preferred_tts_provider=(
                getattr(settings, "VOICE_PREFERRED_TTS_PROVIDER", "") or None
            ),
            stt_priority=_split_csv(getattr(settings, "VOICE_STT_PRIORITY", "")),
            tts_priority=_split_csv(getattr(settings, "VOICE_TTS_PRIORITY", "")),
            preferred_language=(
                getattr(settings, "VOICE_PREFERRED_LANGUAGE", "") or None
            ),
        )


@dataclass(frozen=True)
class RoutingDecision:
    """Authoritative record of the provider, model, and voice used per turn."""

    kind: str  # "stt" or "tts"
    provider: str
    model: str
    voice: str
    language: str
    mode: str
    offline: bool
    fallback_used: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_tts_language(
    text: str,
    preferred_language: Optional[str] = None,
) -> str:
    """Detect whether *text* is English (``en``), Hindi (``hi``), or ``mixed``."""

    has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in text)
    has_latin = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in text)
    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "hi"
    if has_latin:
        return "en"
    if preferred_language in {"en", "hi", "mixed"}:
        return preferred_language
    return "en"


def _is_provider_healthy(provider: Any) -> Tuple[bool, Dict[str, Any]]:
    """Return ``(healthy, health_dict)`` without raising on probe errors."""

    try:
        if not provider.is_available():
            return False, {}
    except Exception:
        return False, {}

    try:
        health = provider.health_check() or {}
    except Exception:
        return False, {}

    if isinstance(health, dict):
        if health.get("available") is False or health.get("healthy") is False:
            return False, health
        return True, health
    return True, {}


def _language_match_score(
    provider: Any,
    language: str,
    *,
    kind: str,
) -> Optional[int]:
    """Return a compatibility score (higher is better), or None if incompatible."""

    caps = provider.capabilities
    langs = tuple(l.lower() for l in getattr(caps, "languages", ()))
    if not langs:
        return 1

    lang = (language or "en").lower()
    if lang == "mixed":
        if kind == "stt" and getattr(caps, "mixed_hindi_english", False):
            return 3
        if "hi" in langs and "en" in langs:
            return 3
        if "hi" in langs:
            return 2
        if "en" in langs:
            return 1
        return None

    if lang in langs:
        return 3
    return None


class HybridVoiceRouter:
    """Shared policy router for STT and TTS provider registries."""

    def __init__(self, policy: Optional[VoiceRoutingPolicy] = None) -> None:
        self.policy = policy or VoiceRoutingPolicy()

    def rank_stt_candidates(
        self,
        providers: Dict[str, Any],
        enabled: Dict[str, bool],
        *,
        selected_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[Tuple[Any, str, Dict[str, Any]]]:
        """Return ordered ``(provider, effective_language, health)`` candidates."""

        effective_lang = (language or self.policy.preferred_language or "mixed").lower()
        return self._rank_candidates(
            providers,
            enabled,
            kind="stt",
            language=effective_lang,
            preferred_provider=self.policy.preferred_stt_provider,
            priority=self.policy.stt_priority,
            selected_name=selected_name,
        )

    def rank_tts_candidates(
        self,
        providers: Dict[str, Any],
        enabled: Dict[str, bool],
        *,
        selected_name: Optional[str] = None,
        text: str = "",
        language: Optional[str] = None,
    ) -> List[Tuple[Any, str, Dict[str, Any]]]:
        """Return ordered ``(provider, effective_language, health)`` candidates."""

        effective_lang = (
            language.lower()
            if language
            else detect_tts_language(text, self.policy.preferred_language)
        )
        return self._rank_candidates(
            providers,
            enabled,
            kind="tts",
            language=effective_lang,
            preferred_provider=self.policy.preferred_tts_provider,
            priority=self.policy.tts_priority,
            selected_name=selected_name,
        )

    def build_decision(
        self,
        *,
        kind: str,
        provider: Any,
        language: str,
        health: Dict[str, Any],
        fallback_used: bool = False,
        reason: str = "",
    ) -> RoutingDecision:
        """Create a :class:`RoutingDecision` from the chosen provider."""

        caps = provider.capabilities
        model = str(
            getattr(caps, "model_name", "")
            or health.get("model")
            or health.get("model_dir")
            or provider.name
        )
        voice = str(getattr(caps, "voice_name", "") or "")
        if kind == "tts" and not caps.offline and isinstance(health, dict):
            if language in {"hi", "mixed"} and health.get("hindi_voice"):
                voice = str(health["hindi_voice"])
            elif health.get("english_voice"):
                voice = str(health["english_voice"])

        return RoutingDecision(
            kind=kind,
            provider=provider.name,
            model=model,
            voice=voice,
            language=language,
            mode=self.policy.mode,
            offline=bool(caps.offline),
            fallback_used=fallback_used,
            reason=reason,
        )

    def _rank_candidates(
        self,
        providers: Dict[str, Any],
        enabled: Dict[str, bool],
        *,
        kind: str,
        language: str,
        preferred_provider: Optional[str],
        priority: Sequence[str],
        selected_name: Optional[str],
    ) -> List[Tuple[Any, str, Dict[str, Any]]]:
        mode = self.policy.mode
        priority_index = {name: idx for idx, name in enumerate(priority)}
        scored: List[Tuple[Tuple[int, int, int, int, int, int], Any, Dict[str, Any]]] = []

        for reg_idx, (name, provider) in enumerate(providers.items()):
            if not enabled.get(name, False):
                continue

            is_offline = bool(provider.capabilities.offline)
            if mode == VoiceRoutingMode.OFFLINE_ONLY and not is_offline:
                continue
            if (
                mode == VoiceRoutingMode.LOCAL_PREFERRED
                and not is_offline
                and not self.policy.allow_cloud_fallback
            ):
                continue

            lang_score = _language_match_score(provider, language, kind=kind)
            if lang_score is None:
                continue

            healthy, health = _is_provider_healthy(provider)
            if not healthy:
                continue

            # Lower tuple sorts first.
            if mode == VoiceRoutingMode.LOCAL_PREFERRED:
                locality_rank = 0 if is_offline else 1
            else:
                # In offline-only all are offline; in cloud-allowed local & cloud
                # share the primary tier so preference/priority/language decide.
                locality_rank = 0

            pref_rank = 0 if preferred_provider and name == preferred_provider else 1
            prio_rank = priority_index.get(name, len(priority_index) + 1)
            selected_rank = 0 if selected_name and name == selected_name else 1
            sort_key = (
                locality_rank,
                pref_rank,
                prio_rank,
                -lang_score,
                selected_rank,
                reg_idx,
            )
            scored.append((sort_key, provider, health))

        scored.sort(key=lambda item: item[0])
        return [(provider, language, health) for _, provider, health in scored]
