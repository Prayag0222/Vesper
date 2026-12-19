"""
Voice provider contracts for VESPER (STT and TTS).

Defines the STT and TTS provider protocols and capability metadata so
operators can add, remove, enable, disable, select, and test voice
providers through the registries without editing protected Core code.

Core never imports a concrete provider; it routes through
:class:`app.voice.providers.registry.STTProviderRegistry` and
:class:`app.voice.providers.registry.TTSProviderRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class STTCapabilities:
    """Static, provider-declared STT capability metadata."""

    languages: tuple[str, ...] = field(default_factory=tuple)
    """Languages the provider can transcribe (ISO-639-1 codes)."""

    streaming: bool = False
    """Whether the provider supports streaming/interim transcripts."""

    offline: bool = True
    """Whether the provider works without network access."""

    mixed_hindi_english: bool = False
    """Whether the provider reliably decodes mixed Hindi-English (Hinglish)."""

    model_name: str = ""
    device: str = "cpu"
    compute_type: str = "unknown"


class STTProvider(Protocol):
    """A swappable speech-to-text provider."""

    name: str
    capabilities: STTCapabilities

    def is_available(self) -> bool:
        """True if the provider can serve a transcription right now."""

    def health_check(self) -> Dict[str, Any]:
        """Return provider health/telemetry. Must not contain secrets."""

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> dict:
        """Transcribe mono float32 16 kHz audio into a dict payload.

        The payload must contain at least ``"text"``.
        """

    def close(self) -> None:
        """Release provider resources."""


@dataclass(frozen=True)
class TTSCapabilities:
    """Static, provider-declared TTS capability metadata."""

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
    """A swappable text-to-speech provider."""

    name: str
    capabilities: TTSCapabilities

    def is_available(self) -> bool:
        """True if the provider can synthesize speech right now."""

    def health_check(self) -> Dict[str, Any]:
        """Return provider health/telemetry. Must not contain secrets."""

    def synthesize(self, text: str) -> Iterable[tuple[np.ndarray, int]]:
        """Synthesize *text* into (audio_array, sample_rate) chunks.

        Each chunk is mono float32 PCM at ``sample_rate`` Hz.
        """

    def close(self) -> None:
        """Release provider resources."""
