"""
Indic-Transcribe-Flex STT provider adapter.

Wraps the production
:class:`app.voice_v2.recognition.stt_engine.SpeechToTextEngine`
(Indic-Transcribe-Flex OpenVINO INT8, CPU) so it can be managed through the
STT provider registry.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from app.voice.providers.contracts import STTCapabilities, STTProvider


class IndicTranscribeProvider(STTProvider):
    """Adapter around Indic-Transcribe-Flex OpenVINO INT8 (CPU, offline)."""

    name = "indic-transcribe-flex"

    def __init__(self, engine: Optional[object] = None) -> None:
        if engine is None:
            from app.voice_v2.recognition.config import STTConfig
            from app.voice_v2.recognition.stt_engine import SpeechToTextEngine

            self._engine = SpeechToTextEngine(STTConfig())
        else:
            self._engine = engine

        self.capabilities = STTCapabilities(
            languages=("hi", "en"),
            streaming=False,
            offline=True,
            mixed_hindi_english=True,
            model_name="indic-transcribe-flex-openvino-int8",
            device="cpu",
            compute_type="int8",
        )
        self._available: Optional[bool] = None

    # ---------------------------------------------------------------
    # STTProvider contract
    # ---------------------------------------------------------------

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            manager = getattr(self._engine, "model_manager", None)
            if manager is not None and hasattr(manager, "get_model"):
                manager.get_model()
            else:
                self._engine.get_model()
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def health_check(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "available": self.is_available(),
            "model": self.capabilities.model_name,
            "device": self.capabilities.device,
            "offline": self.capabilities.offline,
        }

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> dict:
        result = self._engine.transcribe(audio, language=language, mode=mode)
        return self._to_dict(result)

    def close(self) -> None:
        self._engine.close()

    @staticmethod
    def _to_dict(result: Any) -> dict:
        if hasattr(result, "to_dict"):
            return result.to_dict()
        if isinstance(result, dict):
            return dict(result)
        return {
            "text": str(result),
            "device": "cpu",
            "processing_seconds": 0.0,
        }
