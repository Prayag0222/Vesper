"""
Pocket Hindi TTS provider adapter.

Wraps the local ``pocket_tts`` Hindi CPU model as a
:class:`app.voice.providers.tts_contracts.TTSProvider`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.voice.providers.tts_contracts import TTSCapabilities, TTSProvider


class PocketHindiProvider(TTSProvider):
    """Local offline Pocket Hindi TTS provider."""

    name = "pocket-hindi"

    def __init__(self, model_dir: Optional[str | Path] = None) -> None:
        raw_dir = model_dir if model_dir is not None else settings.POCKET_HINDI_TTS_DIR
        self._model_dir: Optional[Path] = Path(raw_dir) if raw_dir else None
        self._model: Optional[Any] = None
        self._loaded: bool = False
        self.capabilities = TTSCapabilities(
            languages=("hi",),
            streaming=True,
            offline=True,
            sample_rate=22050,
            voice_name=self.name,
        )

    # ---------------------------------------------------------------
    # TTSProvider contract
    # ---------------------------------------------------------------

    def is_available(self) -> bool:
        if self._model_dir is None or not self._model_dir.is_dir():
            return False
        try:
            importlib.import_module("pocket_tts")
        except Exception:
            return False
        return True

    def health_check(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "available": self.is_available(),
            "model_dir": str(self._model_dir) if self._model_dir else "",
            "loaded": self._model is not None,
            "offline": self.capabilities.offline,
            "language": self.capabilities.languages,
        }

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if self._loaded:
            raise RuntimeError("Pocket Hindi model failed to load")
        self._loaded = True
        if self._model_dir is None or not self._model_dir.is_dir():
            raise FileNotFoundError(
                f"Pocket Hindi model directory not found: {self._model_dir}"
            )
        module = importlib.import_module("pocket_tts")
        cls = getattr(module, "TTS", None)
        if cls is None:
            raise RuntimeError("pocket_tts.TTS class not found")
        if hasattr(cls, "from_pretrained"):
            self._model = cls.from_pretrained(str(self._model_dir), device="cpu")
        elif hasattr(cls, "load"):
            self._model = cls.load(str(self._model_dir), device="cpu")
        else:
            raise RuntimeError("pocket_tts.TTS has neither from_pretrained nor load")
        return self._model

    def synthesize(self, text: str) -> Iterable[Tuple[np.ndarray, int]]:
        model = self._ensure_loaded()
        if hasattr(model, "generate"):
            result = model.generate(text=text)
        elif hasattr(model, "synthesize"):
            result = model.synthesize(text)
        else:
            raise RuntimeError("Pocket Hindi model has neither generate nor synthesize")

        if hasattr(result, "__iter__") and not isinstance(result, np.ndarray):
            chunks = list(result)
        else:
            chunks = [result]

        for chunk in chunks:
            audio = getattr(chunk, "audio_float_array", chunk)
            if not isinstance(audio, np.ndarray):
                audio = np.asarray(audio, dtype=np.float32)
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                continue
            source_rate = int(getattr(chunk, "sample_rate", self.capabilities.sample_rate))
            yield audio, source_rate

    def close(self) -> None:
        self._model = None
        self._loaded = False
