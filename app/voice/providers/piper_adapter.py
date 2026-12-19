"""
Piper TTS provider adapter.

Wraps a single Piper voice model as a :class:`app.voice.providers.tts_contracts.TTSProvider`.
Used for the local, offline default TTS (English Lessac, Hindi Priyamvada).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional, Tuple

import numpy as np

from app.voice.providers.tts_contracts import TTSCapabilities, TTSProvider

if TYPE_CHECKING:
    from piper import PiperVoice


class PiperProvider(TTSProvider):
    """A single Piper voice model as a TTS provider."""

    def __init__(
        self,
        name: str,
        model_path: str | Path,
        *,
        language: str,
        use_cuda: bool = False,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Piper voice model not found: {self.model_path}")

        self._voice: Optional[PiperVoice] = None
        self._use_cuda = bool(use_cuda)
        self.capabilities = TTSCapabilities(
            languages=(language,),
            streaming=True,
            offline=True,
            sample_rate=22050,
            voice_name=name,
        )
        self._sample_rate: Optional[int] = None

    # ---------------------------------------------------------------
    # TTSProvider contract
    # ---------------------------------------------------------------

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def health_check(self):
        return {
            "provider": self.name,
            "available": self.is_available(),
            "model": str(self.model_path),
            "offline": self.capabilities.offline,
            "language": self.capabilities.languages,
        }

    def _ensure_loaded(self) -> "PiperVoice":
        if self._voice is None:
            from piper import PiperVoice

            self._voice = PiperVoice.load(
                model_path=str(self.model_path),
                use_cuda=self._use_cuda,
            )
            self._sample_rate = int(self._voice.config.sample_rate)
            self.capabilities = TTSCapabilities(
                languages=self.capabilities.languages,
                streaming=self.capabilities.streaming,
                offline=self.capabilities.offline,
                sample_rate=self._sample_rate,
                voice_name=self.capabilities.voice_name,
            )
        return self._voice

    def synthesize(
        self,
        text: str,
    ) -> Iterable[Tuple[np.ndarray, int]]:
        voice = self._ensure_loaded()
        source_rate = self._sample_rate or int(voice.config.sample_rate)
        for chunk in voice.synthesize(text):
            audio = chunk.audio_float_array
            if not isinstance(audio, np.ndarray):
                audio = np.asarray(audio, dtype=np.float32)
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                continue
            yield audio, source_rate

    def close(self) -> None:
        self._voice = None
        self._sample_rate = None
