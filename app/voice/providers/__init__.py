"""Voice provider packages for VESPER.

Contains the provider contracts and registries that let operators add, remove,
enable, disable, select, and test voice providers without editing protected
Core code.
"""

from app.voice.providers.contracts import STTCapabilities, STTProvider
from app.voice.providers.indic_adapter import IndicTranscribeProvider
from app.voice.providers.registry import (
    STTProviderRegistry,
    NoProviderSelectedError as STTNoProviderSelectedError,
    ProviderNotEnabledError as STTProviderNotEnabledError,
    ProviderNotFoundError as STTProviderNotFoundError,
)
from app.voice.providers.routing import (
    HybridVoiceRouter,
    RoutingDecision,
    VoiceRoutingMode,
    VoiceRoutingPolicy,
)
from app.voice.providers.tts_contracts import TTSCapabilities, TTSProvider
from app.voice.providers.tts_registry import (
    TTSProviderRegistry,
    NoProviderSelectedError as TTSNoProviderSelectedError,
    ProviderNotEnabledError as TTSProviderNotEnabledError,
    ProviderNotFoundError as TTSProviderNotFoundError,
)
from app.voice.providers.edge_tts_adapter import EdgeTTSProvider
from app.voice.providers.factory import (
    build_default_stt_registry,
    build_default_tts_registry,
)
from app.voice.providers.piper_adapter import PiperProvider
from app.voice.providers.pocket_hindi_adapter import PocketHindiProvider

__all__ = [
    # STT
    "STTCapabilities",
    "STTProvider",
    "STTProviderRegistry",
    "STTNoProviderSelectedError",
    "STTProviderNotEnabledError",
    "STTProviderNotFoundError",
    "IndicTranscribeProvider",
    # TTS
    "TTSCapabilities",
    "TTSProvider",
    "TTSProviderRegistry",
    "TTSNoProviderSelectedError",
    "TTSProviderNotEnabledError",
    "TTSProviderNotFoundError",
    "PiperProvider",
    "EdgeTTSProvider",
    "PocketHindiProvider",
    "build_default_stt_registry",
    "build_default_tts_registry",
    # Routing
    "HybridVoiceRouter",
    "RoutingDecision",
    "VoiceRoutingMode",
    "VoiceRoutingPolicy",
]
