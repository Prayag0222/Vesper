"""
edge-tts cloud TTS provider adapter.

Optional cloud TTS used only when cloud TTS is explicitly enabled and
permitted by policy. Falls are never silent: :meth:`is_available` reports
whether credentials/network configuration permit a call, and synthesis errors
surface so the caller (Core) can fall back to the local provider.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.voice.providers.tts_contracts import TTSCapabilities, TTSProvider


class EdgeTTSProvider(TTSProvider):
    """Cloud edge-tts adapter, gated on ``HYBRID_TTS_ONLINE_ENABLED``."""

    name = "edge-tts"

    def __init__(self) -> None:
        self.capabilities = TTSCapabilities(
            languages=("en", "hi"),
            streaming=True,
            offline=False,
            sample_rate=24000,
            voice_name=settings.ONLINE_TTS_ENGLISH_VOICE,
        )
        self._module: Optional[object] = None

    # ---------------------------------------------------------------
    # TTSProvider contract
    # ---------------------------------------------------------------

    def is_available(self) -> bool:
        if (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower() == "offline-only":
            return False
        if not settings.HYBRID_TTS_ONLINE_ENABLED:
            return False
        try:
            self._ensure_module()
        except Exception:
            return False
        return True

    def _ensure_module(self):
        if self._module is None:
            import edge_tts

            self._module = edge_tts
        return self._module

    def health_check(self):
        return {
            "provider": self.name,
            "available": self.is_available(),
            "online_enabled": settings.HYBRID_TTS_ONLINE_ENABLED,
            "english_voice": settings.ONLINE_TTS_ENGLISH_VOICE,
            "hindi_voice": settings.ONLINE_TTS_HINDI_VOICE,
            "timeout_seconds": settings.ONLINE_TTS_TIMEOUT_SECONDS,
            "offline": self.capabilities.offline,
        }

    def synthesize(
        self,
        text: str,
    ) -> Iterable[Tuple[np.ndarray, int]]:
        if (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower() == "offline-only":
            raise RuntimeError("Cloud TTS is blocked in offline-only mode")
        import asyncio

        edge_tts = self._ensure_module()

        voice = settings.ONLINE_TTS_HINDI_VOICE if self._contains_hindi(text) else settings.ONLINE_TTS_ENGLISH_VOICE

        async def collect() -> bytes:
            communicate = edge_tts.Communicate(text, voice)
            mp3 = bytearray()
            async for message in communicate.stream():
                if message.get("type") == "audio":
                    mp3.extend(message["data"])
            return bytes(mp3)

        mp3_data = asyncio.run(
            asyncio.wait_for(
                collect(),
                timeout=settings.ONLINE_TTS_TIMEOUT_SECONDS,
            )
        )
        if not mp3_data:
            return

        import soundfile as sf
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(mp3_data)
            mp3_path = tmp.name
        try:
            audio, source_rate = sf.read(mp3_path, dtype="float32", always_2d=False)
            if audio.ndim != 1:
                audio = audio.mean(axis=1)
            audio = np.ascontiguousarray(audio, dtype=np.float32)
            yield audio, int(source_rate)
        finally:
            try:
                Path(mp3_path).unlink()
            except Exception:
                pass

    @staticmethod
    def _contains_hindi(text: str) -> bool:
        return any("\u0900" <= character <= "\u097F" for character in text)

    def close(self) -> None:
        self._module = None
