"""
TTS provider contracts for VESPER.

Defines the TTS provider protocol and capability metadata so operators can
add, remove, enable, disable, select, and test text-to-speech providers
through the registry without editing protected Core code.

Core never imports a concrete provider; it routes through
:class:`app.voice.providers.tts_registry.TTSProviderRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class TTSCapabilities:
    """Static, provider-declared capability metadata."""

    languages: tuple[str, ...] = field(default_factory=tuple)
    """Languages the provider can synthesize (ISO-639-1 codes)."""

    streaming: bool = True
    """Whether the provider can produce audio incrementally per segment."""

    offline: bool = True
    """Whether the provider works without network access."""

    sample_rate: int = 22050
    """Native sample rate of produced audio (Hz)."""

    voice_name: str = ""
    """Human-readable voice identity, when the provider has a stable one."""


class TTSProvider(Protocol):
    """A swappable text-to-speech provider.

    Implementations wrap a concrete engine (Piper, edge-tts, pocket-hindi,
    etc.) and expose it through a stable, provider-agnostic contract. Core
    never references a concrete provider.
    """

    name: str
    capabilities: TTSCapabilities

    def is_available(self) -> bool:
        """True if the provider can synthesize speech right now."""

    def health_check(self) -> Dict[str, Any]:
        """Return provider health/telemetry. Must not contain secrets."""

    def synthesize(self, text: str) -> Iterable[tuple[np.ndarray, int]]:
        """Synthesize *text* into (audio_array, sample_rate) chunks.

        Each chunk is mono float32 PCM at ``sample_rate`` Hz. The caller is
        responsible for resampling to its output rate and for ordering.
        """

    def close(self) -> None:
        """Release provider resources."""
