"""Voice provider packages for VESPER.

Contains the provider contracts, adapters, routing policy, and registries
that let operators add, remove, enable, disable, select, and test voice
providers without editing protected Core code.
"""

from app.voice.providers.adapters import (
    EdgeTTSProvider,
    IndicTranscribeProvider,
    OnlineSTTProvider,
    PiperProvider,
    PocketHindiProvider,
)
from app.voice.providers.contracts import (
    STTCapabilities,
    STTProvider,
    TTSCapabilities,
    TTSProvider,
)
from app.voice.providers.registry import (
    BaseProviderRegistry,
    NoProviderSelectedError,
    ProviderNotEnabledError,
    ProviderNotFoundError,
    STTProviderRegistry,
    TTSProviderRegistry,
    build_default_stt_registry,
    build_default_tts_registry,
)
from app.voice.providers.routing import (
    HybridVoiceRouter,
    RoutingDecision,
    VoiceRoutingMode,
    VoiceRoutingPolicy,
)

# Backwards-compatible aliases for split error names.
STTNoProviderSelectedError = NoProviderSelectedError
STTProviderNotEnabledError = ProviderNotEnabledError
STTProviderNotFoundError = ProviderNotFoundError
TTSNoProviderSelectedError = NoProviderSelectedError
TTSProviderNotEnabledError = ProviderNotEnabledError
TTSProviderNotFoundError = ProviderNotFoundError

__all__ = [
    # Contracts
    "STTCapabilities",
    "STTProvider",
    "TTSCapabilities",
    "TTSProvider",
    # Registries & Factories
    "BaseProviderRegistry",
    "STTProviderRegistry",
    "TTSProviderRegistry",
    "NoProviderSelectedError",
    "ProviderNotEnabledError",
    "ProviderNotFoundError",
    "STTNoProviderSelectedError",
    "STTProviderNotEnabledError",
    "STTProviderNotFoundError",
    "TTSNoProviderSelectedError",
    "TTSProviderNotEnabledError",
    "TTSProviderNotFoundError",
    "build_default_stt_registry",
    "build_default_tts_registry",
    # Adapters
    "IndicTranscribeProvider",
    "OnlineSTTProvider",
    "PiperProvider",
    "PocketHindiProvider",
    "EdgeTTSProvider",
    # Routing
    "HybridVoiceRouter",
    "RoutingDecision",
    "VoiceRoutingMode",
    "VoiceRoutingPolicy",
]
