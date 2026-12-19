import logging
import queue
import re
import asyncio
import importlib
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from piper import PiperVoice
from app.voice.text_normalizer import normalize_for_speech
from app.core.config import settings
from app.voice.providers.tts_registry import TTSProviderRegistry, NoProviderSelectedError


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SpeechChunk:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _SpeechPosition:
    start: int
    end: int


class TextToSpeech:
    """
    VESPER Text-to-Speech engine.

    English:
        Piper Lessac Medium

    Hindi:
        Piper Priyamvada Medium

    Features:
        - Automatic Hindi/English detection
        - Separate Piper models for each language
        - Streaming speech synthesis
        - Background audio generation
        - Bounded producer-consumer pipeline
        - Thread-safe playback
        - Audio sample-rate conversion
        - Safe resource cleanup
    """

    # --------------------------------------------------
    # VOICE CONFIGURATION
    # --------------------------------------------------

    ENGLISH_VOICE_PATH = Path(
        r"D:\Edith\en_US-lessac-medium.onnx"
    )

    HINDI_VOICE_PATH = Path(
        r"D:\Edith\models\tts\hindi\hi_IN-priyamvada-medium.onnx"
    )

    AUDIO_QUEUE_SIZE = 4
    QUEUE_TIMEOUT = 0.1

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

    def __init__(
        self,
        voice_path: Optional[str] = None,
        hindi_voice_path: Optional[str] = None,
        tts_registry: Optional[TTSProviderRegistry] = None,
    ):

        # Optional arguments preserve compatibility with
        # existing code that passes voice_path explicitly.
        self.english_voice_path = Path(
            voice_path or self.ENGLISH_VOICE_PATH
        )

        self.hindi_voice_path = Path(
            hindi_voice_path or self.HINDI_VOICE_PATH
        )

        self._speech_lock = threading.Lock()
        self._closed = False
        self._tts_registry = tts_registry
        self._pocket_hindi_model = None
        self._pocket_hindi_loaded = False
        self._cancel_event: Optional[threading.Event] = None

        self.output_stream = None

        if self._tts_registry is not None:
            # Modular provider path: providers own their own model loading.
            # Do not eagerly load legacy Piper weights.
            self.english_voice = None
            self.hindi_voice = None
            self.voice = None
            selected = self._tts_registry.selected()
            self.english_sample_rate = (
                int(selected.capabilities.sample_rate)
                if selected is not None
                else 22050
            )
            self.hindi_sample_rate = self.english_sample_rate
            self.sample_rate = self.english_sample_rate
        else:
            # Validate both models before initializing Piper.
            for path in (
                self.english_voice_path,
                self.hindi_voice_path,
            ):

                if not path.is_file():
                    raise FileNotFoundError(
                        f"Piper voice model not found: {path}"
                    )

            print("[TTS] Loading English Lessac voice...")

            self.english_voice = PiperVoice.load(
                model_path=str(self.english_voice_path),
                use_cuda=False,
            )

            print("[TTS] Loading Hindi Priyamvada voice...")

            self.hindi_voice = PiperVoice.load(
                model_path=str(self.hindi_voice_path),
                use_cuda=False,
            )

            # Keep the existing self.voice attribute pointing
            # to the English model for compatibility.
            self.voice = self.english_voice

            self.english_sample_rate = (
                self.english_voice.config.sample_rate
            )

            self.hindi_sample_rate = (
                self.hindi_voice.config.sample_rate
            )

            # Both models currently use 22050 Hz.
            # English sample rate is the playback stream rate.
            self.sample_rate = self.english_sample_rate

        try:

            self.output_stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                latency="low",
            )

            self.output_stream.start()

        except Exception:

            if self.output_stream is not None:

                try:
                    self.output_stream.close()

                except Exception:
                    pass

            raise

        print("[TTS] Both Piper voices ready.")

        print(
            f"[TTS] English: {self.english_sample_rate} Hz | "
            f"Hindi: {self.hindi_sample_rate} Hz"
        )

    @property
    def last_tts_decision(self):
        """Return the most recent TTS :class:`RoutingDecision`, if any."""
        registry = getattr(self, "_tts_registry", None)
        return registry.last_decision if registry is not None else None

    # --------------------------------------------------
    # LANGUAGE DETECTION
    # --------------------------------------------------

    @staticmethod
    def _contains_hindi(text: str) -> bool:
        """
        Detect Devanagari characters.

        Detection happens before text normalization because
        normalization must not destroy language information.
        """

        return any(
            "\u0900" <= character <= "\u097F"
            for character in text
        )

    def _select_voice(self, text: str):
        """
        Select the appropriate Piper model.

        If an utterance contains Devanagari characters,
        the entire utterance is routed to Hindi.
        """

        if self._contains_hindi(text):

            return (
                self.hindi_voice,
                self.hindi_sample_rate,
                "Hindi",
            )

        return (
            self.english_voice,
            self.english_sample_rate,
            "English",
        )

    def _try_pocket_hindi(self, text: str):
        if not settings.POCKET_HINDI_TTS_DIR:
            return None

        directory = Path(settings.POCKET_HINDI_TTS_DIR)
        if not directory.is_dir():
            return None

        if not self._pocket_hindi_loaded:
            self._pocket_hindi_loaded = True
            try:
                module = importlib.import_module("pocket_tts")
                cls = getattr(module, "TTS", None)
                if cls is not None:
                    if hasattr(cls, "from_pretrained"):
                        self._pocket_hindi_model = cls.from_pretrained(
                            str(directory),
                            device="cpu",
                        )
                    elif hasattr(cls, "load"):
                        self._pocket_hindi_model = cls.load(
                            str(directory),
                            device="cpu",
                        )
            except Exception:
                self._pocket_hindi_model = None

        if self._pocket_hindi_model is None:
            return None

        try:
            model = self._pocket_hindi_model
            if hasattr(model, "generate"):
                result = model.generate(text=text)
            elif hasattr(model, "synthesize"):
                result = model.synthesize(text)
            else:
                return None

            if hasattr(result, "__iter__") and not isinstance(result, np.ndarray):
                result = list(result)
            elif isinstance(result, np.ndarray):
                result = [result]
            else:
                result = [result]
            return result
        except Exception:
            return None

    def _try_edge_tts(self, text: str, is_hindi: bool):
        if not settings.HYBRID_TTS_ONLINE_ENABLED:
            return None
        try:
            edge_tts = importlib.import_module("edge_tts")
            voice = (
                settings.ONLINE_TTS_HINDI_VOICE
                if is_hindi
                else settings.ONLINE_TTS_ENGLISH_VOICE
            )

            async def collect():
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
                return None

            with tempfile.NamedTemporaryFile(
                suffix=".mp3",
                delete=False,
            ) as tmp:
                tmp.write(mp3_data)
                mp3_path = tmp.name
            try:
                import soundfile as sf
                audio, source_rate = sf.read(
                    mp3_path,
                    dtype="float32",
                    always_2d=False,
                )
                if audio.ndim != 1:
                    audio = audio.mean(axis=1)
                return [(np.ascontiguousarray(audio), source_rate)]
            finally:
                try:
                    Path(mp3_path).unlink()
                except Exception:
                    pass
        except Exception:
            return None

    # --------------------------------------------------
    # AUDIO RESAMPLING
    # --------------------------------------------------

    @staticmethod
    def _resample_audio(
        audio: np.ndarray,
        source_rate: int,
        target_rate: int,
    ) -> np.ndarray:
        """
        Convert audio to the playback stream's sample rate.

        Linear interpolation is used only when the rates differ.
        """

        if source_rate == target_rate:
            return audio

        if audio.size == 0:
            return audio

        target_length = int(
            len(audio) * target_rate / source_rate
        )

        if target_length <= 0:
            return np.array([], dtype=np.float32)

        old_positions = np.arange(
            len(audio),
            dtype=np.float32,
        )

        new_positions = np.linspace(
            0,
            len(audio) - 1,
            target_length,
            dtype=np.float32,
        )

        return np.interp(
            new_positions,
            old_positions,
            audio,
        ).astype(np.float32)

    # --------------------------------------------------
    # AUDIO PRODUCER
    # --------------------------------------------------

    def _produce_audio(
        self,
        speech_queue,
        audio_queue,
        stop_event,
        errors,
    ):
        """
        Generate speech in a background thread.

        Text is processed incrementally. The selected voice
        remains unchanged for each individual text segment.
        """

        def put_audio(audio):

            while not stop_event.is_set():

                try:

                    audio_queue.put(
                        audio,
                        timeout=self.QUEUE_TIMEOUT,
                    )

                    return True

                except queue.Full:
                    continue

            return False

        try:

            while not stop_event.is_set():

                try:

                    item = speech_queue.get()

                except Exception:
                    break

                try:

                    if item is None:
                        break

                    speech_position = None
                    if isinstance(item, SpeechChunk):
                        text = item.text
                        speech_position = _SpeechPosition(item.start, item.end)
                    else:
                        text = item

                    if not isinstance(text, str):
                        continue

                    if not text.strip():
                        continue

                    text = re.sub(
                        r"[\U00010000-\U0010ffff\u2600-\u27BF]+",
                        "",
                        text,
                    )
                    text = re.sub(
                        r"\*\*|\*|#|\\frac|\\times|\\\(|\\\)",
                        "",
                        text,
                    )
                    clean_text = normalize_for_speech(text)
                    if not clean_text:
                        continue

                    position_sent = False
                    tts_registry = getattr(self, "_tts_registry", None)

                    if tts_registry is not None:
                        # Modular provider path: synthesize through the selected
                        # provider with bounded offline fallback.
                        try:
                            for audio, source_rate in tts_registry.synthesize_with_fallback(
                                clean_text
                            ):
                                if stop_event.is_set():
                                    break
                                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                                if audio.size == 0:
                                    continue
                                audio = self._resample_audio(
                                    audio,
                                    source_rate,
                                    self.sample_rate,
                                )
                                if not position_sent and speech_position is not None:
                                    if not put_audio(speech_position):
                                        break
                                    position_sent = True
                                if not put_audio(audio):
                                    break
                        except NoProviderSelectedError:
                            pass
                        decision = getattr(tts_registry, "last_decision", None)
                        if decision is not None:
                            logger.info(
                                "TTS turn | provider=%s model=%s voice=%s "
                                "language=%s mode=%s offline=%s fallback=%s",
                                decision.provider,
                                decision.model,
                                decision.voice,
                                decision.language,
                                decision.mode,
                                decision.offline,
                                decision.fallback_used,
                            )
                        continue

                    is_hindi = self._contains_hindi(clean_text)
                    edge_audio = self._try_edge_tts(clean_text, is_hindi)

                    if edge_audio is not None:
                        print(f"[TTS] Speaking: {'Hindi' if is_hindi else 'English'} (online)")
                        for audio, source_rate in edge_audio:
                            if stop_event.is_set():
                                break
                            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                            if audio.size == 0:
                                continue
                            audio = self._resample_audio(
                                audio,
                                source_rate,
                                self.sample_rate,
                            )
                            if not position_sent and speech_position is not None:
                                if not put_audio(speech_position):
                                    break
                                position_sent = True
                            if not put_audio(audio):
                                break
                        continue

                    pocket_result = (
                        self._try_pocket_hindi(clean_text)
                        if is_hindi
                        else None
                    )
                    if pocket_result is not None:
                        print("[TTS] Speaking: Hindi (pocket-tts CPU)")
                        for pocket_chunk in pocket_result:
                            if stop_event.is_set():
                                break
                            audio = getattr(
                                pocket_chunk,
                                "audio_float_array",
                                pocket_chunk,
                            )
                            if not isinstance(audio, np.ndarray):
                                audio = np.asarray(audio, dtype=np.float32)
                            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                            if audio.size == 0:
                                continue
                            source_rate = getattr(pocket_chunk, "sample_rate", 22050)
                            audio = self._resample_audio(
                                audio,
                                source_rate,
                                self.sample_rate,
                            )
                            if not position_sent and speech_position is not None:
                                if not put_audio(speech_position):
                                    break
                                position_sent = True
                            if not put_audio(audio):
                                break
                        continue

                    selected_voice, source_rate, language = self._select_voice(clean_text)
                    if selected_voice is None:
                        continue
                    print(f"[TTS] Speaking: {language}")
                    for chunk in selected_voice.synthesize(clean_text):
                        if stop_event.is_set():
                            break
                        audio = chunk.audio_float_array
                        if not isinstance(audio, np.ndarray):
                            audio = np.asarray(audio, dtype=np.float32)
                        if audio.size == 0:
                            continue
                        if audio.dtype != np.float32:
                            audio = audio.astype(np.float32, copy=False)
                        if not audio.flags.c_contiguous:
                            audio = np.ascontiguousarray(audio)
                        audio = self._resample_audio(
                            audio,
                            source_rate,
                            self.sample_rate,
                        )
                        if not position_sent and speech_position is not None:
                            if not put_audio(speech_position):
                                break
                            position_sent = True
                        if not put_audio(audio):
                            break

                finally:

                    speech_queue.task_done()

        except Exception as error:

            errors.append(error)

        finally:

            # Signal the playback consumer that generation ended.
            if stop_event.is_set():
                while True:
                    try:
                        speech_queue.get_nowait()
                        speech_queue.task_done()
                    except queue.Empty:
                        break
            else:
                put_audio(None)

    # --------------------------------------------------
    # STREAMING PLAYBACK
    # --------------------------------------------------

    def cancel(self) -> None:
        """Cancel any active streaming synthesis and playback."""

        cancel_event = getattr(self, "_cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        output_stream = getattr(self, "output_stream", None)
        if output_stream is not None and hasattr(output_stream, "abort"):
            try:
                output_stream.abort()
            except Exception:
                pass

    def speak_stream(
        self,
        speech_queue,
        on_speech_progress: Callable[[int, int], None] | None = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        """
        Synthesize and play speech concurrently.

        Existing public interface is preserved.
        """

        if self._closed:
            raise RuntimeError("TTS engine is closed.")

        with self._speech_lock:

            if self._closed:
                raise RuntimeError("TTS engine is closed.")

            output_stream = self.output_stream

            if output_stream is None:
                raise RuntimeError(
                    "Audio output stream is not initialized."
                )

            if getattr(output_stream, "active", True) is False and hasattr(
                output_stream, "start"
            ):
                output_stream.start()

            audio_queue = queue.Queue(
                maxsize=self.AUDIO_QUEUE_SIZE
            )

            stop_event = cancel_event if cancel_event is not None else threading.Event()
            self._cancel_event = stop_event
            errors = []
            playback_started = time.perf_counter()
            first_audio_ms = None

            producer = threading.Thread(
                target=self._produce_audio,
                args=(
                    speech_queue,
                    audio_queue,
                    stop_event,
                    errors,
                ),
                name="EDITH-TTS-Producer",
                daemon=True,
            )

            producer.start()

            playback_error = None

            try:

                while not stop_event.is_set():

                    try:
                        audio = audio_queue.get(timeout=self.QUEUE_TIMEOUT)
                    except queue.Empty:
                        continue

                    if audio is None:
                        break

                    if isinstance(audio, _SpeechPosition):
                        if on_speech_progress is not None:
                            try:
                                on_speech_progress(audio.start, audio.end)
                            except Exception:
                                logger.exception(
                                    "Could not update speech-follow UI"
                                )
                        continue

                    audio = np.asarray(
                        audio,
                        dtype=np.float32,
                    ).reshape(-1, 1)

                    if audio.size == 0:
                        continue

                    if first_audio_ms is None:
                        first_audio_ms = (
                            time.perf_counter() - playback_started
                        ) * 1000

                    output_stream.write(audio)

            except Exception as error:

                playback_error = error

            finally:

                if playback_error is not None:
                    stop_event.set()

                # Drain audio_queue so producer cannot block on put_audio()
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                    except queue.Empty:
                        break

                producer.join()
                self._cancel_event = None
                first_audio_label = (
                    "n/a"
                    if first_audio_ms is None
                    else f"{first_audio_ms:.2f}"
                )
                logger.info(
                    "TTS playback timing | first_audio_ms=%s total_ms=%.2f",
                    first_audio_label,
                    (time.perf_counter() - playback_started) * 1000,
                )

            if playback_error is not None:

                raise RuntimeError(
                    f"TTS playback failed: {playback_error}"
                ) from playback_error

            if errors:

                raise RuntimeError(
                    f"Piper synthesis failed: {errors[0]}"
                ) from errors[0]

    # --------------------------------------------------
    # SINGLE SPEECH REQUEST
    # --------------------------------------------------

    def speak(self, text: str):
        """
        Speak a single Hindi or English text string.
        """

        if not isinstance(text, str) or not text.strip():
            return

        if self._closed:
            raise RuntimeError("TTS engine is closed.")

        speech_queue = queue.Queue()

        speech_queue.put(text)
        speech_queue.put(None)

        self.speak_stream(speech_queue)

    # --------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------

    def close(self):
        """
        Stop playback and release both voice models.
        """

        self.cancel()

        with self._speech_lock:

            if self._closed:
                return

            self._closed = True

            if self.output_stream is not None:

                try:
                    self.output_stream.stop()

                finally:
                    self.output_stream.close()

                self.output_stream = None

            self.english_voice = None
            self.hindi_voice = None
            self.voice = None

            tts_registry = getattr(self, "_tts_registry", None)
            if tts_registry is not None:
                tts_registry.close_all()

        print("[TTS] Both Piper voices closed.")
