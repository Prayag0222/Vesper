"""
Concrete STT and TTS provider adapters for VESPER.

Contains:
- :class:`IndicTranscribeProvider` (STT, Indic-Transcribe-Flex OpenVINO INT8, CPU)
- :class:`PiperProvider` (TTS, local offline ONNX — English & Hindi)
- :class:`PocketHindiProvider` (TTS, local offline CPU)
- :class:`EdgeTTSProvider` (TTS, cloud edge-tts, gated on ``HYBRID_TTS_ONLINE_ENABLED``)
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

from app.core.config import settings
from app.voice.providers.contracts import (
    STTCapabilities,
    STTProvider,
    TTSCapabilities,
    TTSProvider,
)

if TYPE_CHECKING:
    from piper import PiperVoice


# ---------------------------------------------------------------------------
# STT Adapters
# ---------------------------------------------------------------------------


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


class OnlineSTTProvider(STTProvider):
    """Cloud OpenAI-compatible STT adapter (e.g. Groq Whisper), gated on ``HYBRID_STT_ONLINE_ENABLED``."""

    def __init__(
        self,
        name: str = "groq-whisper",
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        languages: tuple[str, ...] = ("en", "hi"),
        mixed_hindi_english: bool = True,
    ) -> None:
        self.name = name
        self._base_url_override = base_url
        self._api_key_override = api_key
        self._model_override = model
        self.capabilities = STTCapabilities(
            languages=languages,
            streaming=False,
            offline=False,
            mixed_hindi_english=mixed_hindi_english,
            model_name=model or settings.ONLINE_STT_MODEL,
            device="cloud",
            compute_type="api",
        )

    def _resolved_config(self) -> tuple[str, str, str]:
        base_url = (
            self._base_url_override
            if self._base_url_override is not None
            else settings.ONLINE_STT_API_BASE_URL
        ).strip().rstrip("/")
        api_key = (
            self._api_key_override
            if self._api_key_override is not None
            else settings.ONLINE_STT_API_KEY
        ).strip()
        model = (
            self._model_override
            if self._model_override is not None
            else settings.ONLINE_STT_MODEL
        ).strip() or "whisper-large-v3-turbo"
        return base_url, api_key, model

    def is_available(self) -> bool:
        if (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower() == "offline-only":
            return False
        if not settings.HYBRID_STT_ONLINE_ENABLED:
            return False
        base_url, api_key, _ = self._resolved_config()
        return bool(api_key and base_url.startswith(("http://", "https://")))

    def health_check(self) -> Dict[str, Any]:
        base_url, api_key, model = self._resolved_config()
        return {
            "provider": self.name,
            "available": self.is_available(),
            "online_enabled": settings.HYBRID_STT_ONLINE_ENABLED,
            "model": model,
            "base_url_configured": base_url.startswith(("http://", "https://")),
            "api_key_configured": bool(api_key),
            "timeout_seconds": settings.ONLINE_STT_TIMEOUT_SECONDS,
            "offline": self.capabilities.offline,
        }

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> dict:
        del mode
        if (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower() == "offline-only":
            raise RuntimeError("Cloud STT is blocked in offline-only mode")

        import io
        import time
        import httpx
        import soundfile as sf

        base_url, api_key, model = self._resolved_config()
        if not (api_key and base_url.startswith(("http://", "https://"))):
            raise RuntimeError("Cloud STT is not configured (missing API key or base URL)")

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        buf = io.BytesIO()
        sf.write(buf, arr, 16000, format="WAV", subtype="PCM_16")
        buf.seek(0)

        data: Dict[str, str] = {"model": model, "response_format": "verbose_json"}
        if language and language.lower() in {"en", "hi"}:
            data["language"] = language.lower()

        started = time.perf_counter()
        resp = httpx.post(
            f"{base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data=data,
            files={"file": ("audio.wav", buf.getvalue(), "audio/wav")},
            timeout=settings.ONLINE_STT_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        payload = resp.json()
        elapsed = time.perf_counter() - started
        text = str(payload.get("text", "")).strip()
        return {
            "text": text,
            "language": payload.get("language") or language or "en",
            "model": model,
            "device": "cloud",
            "processing_seconds": elapsed,
        }

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# TTS Adapters
# ---------------------------------------------------------------------------


class PiperProvider(TTSProvider):
    """A single Piper voice model as a local offline TTS provider."""

    def __init__(
        self,
        name: str,
        model_path: str | Path,
        *,
        language: str,
        use_cuda: bool = False,
        length_scale: Optional[float] = None,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Piper voice model not found: {self.model_path}")

        self._voice: Optional[PiperVoice] = None
        self._use_cuda = bool(use_cuda)
        self._length_scale = length_scale
        self.capabilities = TTSCapabilities(
            languages=(language,),
            streaming=True,
            offline=True,
            sample_rate=22050,
            voice_name=name,
        )
        self._sample_rate: Optional[int] = None

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def health_check(self) -> Dict[str, Any]:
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
        length_scale = (
            float(self._length_scale)
            if self._length_scale is not None
            else float(getattr(settings, "PIPER_TTS_LENGTH_SCALE", 1.15))
        )
        syn_config = None
        try:
            from piper.config import SynthesisConfig

            syn_config = SynthesisConfig(length_scale=length_scale)
        except Exception:
            syn_config = None

        chunks = (
            voice.synthesize(text, syn_config=syn_config)
            if syn_config is not None
            else voice.synthesize(text)
        )
        for chunk in chunks:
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

    def is_available(self) -> bool:
        if (getattr(settings, "VOICE_ROUTING_MODE", "") or "").strip().lower() == "offline-only":
            return False
        if not settings.HYBRID_TTS_ONLINE_ENABLED:
            return False
        try:
            self._ensure_module()
        except Exception as exc:
            logger.warning("EdgeTTSProvider unavailable: %s", exc)
            return False
        return True

    def _ensure_module(self):
        if self._module is None:
            import edge_tts

            self._module = edge_tts
        return self._module

    def health_check(self) -> Dict[str, Any]:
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
        import io
        import tempfile
        import soundfile as sf

        edge_tts = self._ensure_module()
        voice = (
            settings.ONLINE_TTS_HINDI_VOICE
            if self._contains_hindi(text)
            else settings.ONLINE_TTS_ENGLISH_VOICE
        )

        rate = str(getattr(settings, "ONLINE_TTS_RATE", "-10%") or "+0%").strip()
        pitch = str(getattr(settings, "ONLINE_TTS_PITCH", "-2Hz") or "+0Hz").strip()

        async def collect() -> bytes:
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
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

        try:
            audio, source_rate = sf.read(
                io.BytesIO(mp3_data), dtype="float32", always_2d=False
            )
        except Exception:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp.write(mp3_data)
                mp3_path = tmp.name
            try:
                audio, source_rate = sf.read(mp3_path, dtype="float32", always_2d=False)
            finally:
                try:
                    Path(mp3_path).unlink()
                except Exception:
                    pass

        if audio.ndim != 1:
            audio = audio.mean(axis=1)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        yield audio, int(source_rate)

    @staticmethod
    def _contains_hindi(text: str) -> bool:
        return any("\u0900" <= character <= "\u097F" for character in text)

    def close(self) -> None:
        self._module = None
