"""
Default production factories for VESPER STT and TTS provider registries.

Constructs and populates :class:`STTProviderRegistry` and
:class:`TTSProviderRegistry` with the existing production adapters so
application startup (``app/main.py``) uses the modular provider layer
without hardcoding concrete engines in Core.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.voice.providers.edge_tts_adapter import EdgeTTSProvider
from app.voice.providers.indic_adapter import IndicTranscribeProvider
from app.voice.providers.piper_adapter import PiperProvider
from app.voice.providers.pocket_hindi_adapter import PocketHindiProvider
from app.voice.providers.registry import STTProviderRegistry
from app.voice.providers.routing import (
    HybridVoiceRouter,
    VoiceRoutingMode,
    VoiceRoutingPolicy,
)
from app.voice.providers.tts_registry import TTSProviderRegistry

logger = logging.getLogger(__name__)

DEFAULT_ENGLISH_PIPER_PATH = Path(r"D:\Edith\en_US-lessac-medium.onnx")
DEFAULT_HINDI_PIPER_PATH = Path(
    r"D:\Edith\models\tts\hindi\hi_IN-priyamvada-medium.onnx"
)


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
    """Create the production TTS registry with Piper, Pocket Hindi, and Edge TTS.

    Preserves existing default semantics:
    - Local Piper English (Lessac) is the default offline primary voice.
    - Local Piper Hindi (Priyamvada) and Pocket Hindi are registered as local
      offline providers.
    - Cloud Edge TTS is registered, enabled and selected only when
      ``settings.HYBRID_TTS_ONLINE_ENABLED`` is True, with automatic fallback to
      enabled local offline providers.
    """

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
