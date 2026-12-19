"""
Voice provider contracts for VESPER.

Defines the STT provider protocol and capability metadata so operators can
add, remove, enable, disable, select, and test voice providers through the
registry without editing protected Core code.

Core never imports a concrete provider; it routes through
:class:`app.voice.providers.registry.STTProviderRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class STTCapabilities:
    """Static, provider-declared capability metadata."""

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
    """A swappable speech-to-text provider.

    Implementations wrap a concrete engine (Indic-Transcribe-Flex,
    faster-whisper, etc.) and expose it through a stable, provider-agnostic
    contract. Core never references a concrete provider.
    """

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

        The payload must contain at least ``"text"``. Provider-specific fields
        (device, processing_seconds, language, segments, ...) may be added.
        """

    def close(self) -> None:
        """Release provider resources."""
