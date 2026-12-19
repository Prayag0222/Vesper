from __future__ import annotations

import logging
import time
from typing import Optional

from dataclasses import dataclass

import numpy as np

from app.core.config import settings
from app.voice_v2.core.audio_input import (
    AudioInputConfig,
    AudioInputService,
)
from app.voice_v2.core.loopback_input import LoopbackInput
from app.voice_v2.processing.aec_processor import EchoCanceller
from app.voice_v2.processing.denoiser import NoiseSuppressor
from app.voice_v2.processing.speaker_gate import SpeakerGate

from app.voice_v2.detection.endpoint_detector import (
    AdaptiveEndpointDetector,
    EndpointConfig,
)

from app.voice_v2.detection.silero_vad import (
    SileroVAD,
    SileroVADConfig,
)

from app.voice_v2.recognition.config import STTConfig
from app.voice_v2.recognition.stt_engine import SpeechToTextEngine
from app.voice_v2.integration.wake_word_adapter import WakeWordAdapter

from app.voice.providers.registry import (
    NoProviderSelectedError,
    STTProviderRegistry,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoiceEngineConfig:

    sample_rate: int = 16000
    block_duration_ms: int = 20

    subscriber_queue_blocks: int = 100

    wake_queue_timeout: float = 0.5

    # Time allowed for the user to begin speaking after EDITH
    # finishes responding. After 7 seconds, EDITH enters sleep mode.
    speech_start_timeout_seconds: float = 7.0

    max_utterance_seconds: float = 600.0
    enable_aec: bool = settings.AUDIO_AEC_ENABLED
    enable_loopback: bool = settings.AUDIO_AEC_LOOPBACK_ENABLED
    denoiser_mode: str = settings.AUDIO_DENOISER_MODE
    enable_agc: bool = settings.AUDIO_AGC_ENABLED
    enable_speaker_filter: bool = settings.AUDIO_SPEAKER_FILTER_ENABLED
    enable_gtcrn: bool | None = None
    speaker_enrollment_path: str | None = (
        settings.AUDIO_SPEAKER_VOICEPRINT_PATH or None
    )
    speaker_similarity_threshold: float = (
        settings.AUDIO_SPEAKER_SIMILARITY_THRESHOLD
    )
    speaker_minimum_rms: float = settings.AUDIO_SPEAKER_MINIMUM_RMS
    speaker_minimum_snr_db: float = settings.AUDIO_SPEAKER_MINIMUM_SNR_DB
    agc_target_rms: float = settings.AUDIO_AGC_TARGET_RMS
    agc_max_gain: float = settings.AUDIO_AGC_MAX_GAIN
    smart_turn_model_path: str | None = None


def _audio_stats(samples) -> tuple[float, float, int, int]:
    """Return (rms, peak, sample_count, clipped_count) for a 1D audio array."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0, 0, 0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(arr)))
    clipped = int(np.sum(np.abs(arr) >= 0.999))
    return rms, peak, int(arr.size), clipped


class VoiceEngine:
    """
    VESPER Voice Engine v2.

    Responsibilities:
        1. Continuously monitor for the wake word.
        2. Capture user speech.
        3. Support multiple conversation turns after one wake word.
        4. Automatically return to wake-word mode after inactivity.

    Public interface:
        wait_for_wake_word()
        listen()
        prepare_for_next_turn()
        hibernate()
        close()

    Only one microphone stream is used.
    """

    def __init__(
        self,
        config: VoiceEngineConfig | None = None,
        *,
        audio_service: AudioInputService | None = None,
        wake_adapter: WakeWordAdapter | None = None,
        vad: SileroVAD | None = None,
        stt: SpeechToTextEngine | None = None,
        stt_registry: Optional[STTProviderRegistry] = None,
    ):

        self.config = config or VoiceEngineConfig()

        self._audio_service = audio_service
        self._owns_audio_service = audio_service is None

        self._wake_adapter = wake_adapter
        self._vad = vad
        self._stt = stt
        self._stt_registry = stt_registry

        self._endpoint: AdaptiveEndpointDetector | None = None
        self._subscription = None
        self._loopback: LoopbackInput | None = None
        self._echo_canceller: EchoCanceller | None = None
        self._noise_suppressor: NoiseSuppressor | None = None
        self._speaker_gate: SpeakerGate | None = None

        self._started = False
        self._wake_detected = False

        # True means EDITH has an active conversation session.
        # Multiple listen() calls are allowed while this is True.
        self._conversation_active = False

        self._closed = False

    @property
    def last_stt_decision(self):
        """Return the most recent STT :class:`RoutingDecision`, if any."""
        return (
            self._stt_registry.last_decision
            if self._stt_registry is not None
            else None
        )

    # --------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------

    def start(self) -> None:

        if self._closed:
            raise RuntimeError("VoiceEngine is closed")

        if self._started:
            return

        if self._audio_service is None:

            audio_config = AudioInputConfig(
                sample_rate=self.config.sample_rate,
                channels=1,
                block_duration_ms=self.config.block_duration_ms,
                dtype="float32",
                subscriber_queue_blocks=self.config.subscriber_queue_blocks,
                start=False,
            )

            self._audio_service = AudioInputService(audio_config)

        if self._vad is None:
            self._vad = SileroVAD(
                SileroVADConfig(
                    sample_rate=self.config.sample_rate
                )
            )

        if self.config.sample_rate == 16000:
            if self.config.enable_aec and self.config.enable_loopback:
                self._loopback = LoopbackInput()
                self._loopback.start()
            denoiser_mode = self.config.denoiser_mode
            if self.config.enable_gtcrn is not None:
                denoiser_mode = (
                    "deepfilternet" if self.config.enable_gtcrn else "off"
                )
            self._echo_canceller = EchoCanceller(
                (
                    self._loopback.get_reference
                    if self._loopback is not None
                    else None
                ),
                enabled=self.config.enable_aec,
                echo_cancellation_enabled=self.config.enable_aec,
                stream_delay_ms=settings.AUDIO_AEC_STREAM_DELAY_MS,
                enable_noise_suppression=denoiser_mode != "off",
            )
            self._noise_suppressor = NoiseSuppressor(
                mode=denoiser_mode,
                aec_noise_suppression_active=(
                    lambda: bool(
                        self._echo_canceller
                        and self._echo_canceller.is_active
                        and self._echo_canceller.has_noise_suppression
                    )
                ),
            )
            self._speaker_gate = SpeakerGate(
                enrollment_path=self.config.speaker_enrollment_path,
                similarity_threshold=self.config.speaker_similarity_threshold,
                minimum_rms=self.config.speaker_minimum_rms,
                minimum_snr_db=self.config.speaker_minimum_snr_db,
                enabled=self.config.enable_speaker_filter,
                agc_enabled=self.config.enable_agc,
                agc_target_rms=self.config.agc_target_rms,
                agc_max_gain=self.config.agc_max_gain,
            )

        if self._wake_adapter is None:
            self._wake_adapter = WakeWordAdapter()

        self._endpoint = AdaptiveEndpointDetector(
            self._vad,
            EndpointConfig(
                sample_rate=self.config.sample_rate,
                max_utterance_seconds=self.config.max_utterance_seconds,
                smart_turn_model_path=self.config.smart_turn_model_path,
                end_silence_ms=settings.AUDIO_VAD_END_SILENCE_MS,
                long_speech_end_silence_ms=(
                    settings.AUDIO_VAD_LONG_SPEECH_END_SILENCE_MS
                ),
                adaptive_pause_end_silence_ms=(
                    settings.AUDIO_VAD_ADAPTIVE_PAUSE_END_SILENCE_MS
                ),
                adaptive_after_speech_ms=(
                    settings.AUDIO_VAD_ADAPTIVE_AFTER_SPEECH_MS
                ),
                near_field_rms_floor=settings.AUDIO_VAD_NEAR_FIELD_RMS_FLOOR,
            ),
        )

        if self._stt is None and self._stt_registry is None:
            self._stt = SpeechToTextEngine(
                STTConfig(
                    sample_rate=self.config.sample_rate
                )
            )

        self._subscription = self._audio_service.subscribe(
            max_blocks=self.config.subscriber_queue_blocks
        )

        if not self._audio_service.is_running:
            self._audio_service.start()

        self._started = True

        logger.info("EDITH Voice Engine v2 started")

    # --------------------------------------------------
    # WAKE WORD MODE
    # --------------------------------------------------

    def wait_for_wake_word(self) -> bool:

        self.start()

        subscription = self._subscription
        wake_adapter = self._wake_adapter

        if subscription is None or wake_adapter is None:
            raise RuntimeError("VoiceEngine initialization incomplete")

        if self._wake_detected:
            return True

        # A new wake session should only begin after the previous
        # conversation has ended.
        if self._conversation_active:
            raise RuntimeError(
                "Cannot wait for wake word during an active conversation"
            )

        # Discard audio left over from the previous conversation/TTS.
        # This prevents EDITH from detecting its own spoken response.
        discarded = subscription.discard_pending()

        # Start wake detection with a clean rolling audio buffer.
        wake_adapter.reset()

        if discarded:
            logger.debug(
                "Discarded %d stale audio blocks before wake detection",
                discarded,
            )

        print("[READY] Waiting for wake word...")

        while not self._closed:

            chunk = subscription.get(
                timeout=self.config.wake_queue_timeout
            )

            if chunk is None:
                continue

            if chunk.overflow_before_capture:
                logger.warning(
                    "Microphone reported an input overflow"
                )

            if wake_adapter.process(chunk.samples):

                self._wake_detected = True

                return True

        return False

    # --------------------------------------------------
    # CONVERSATION MODE
    # --------------------------------------------------


    def listen(self) -> dict | None:
        """
        Listen for one user utterance.

        The first call requires a wake-word detection.
        Subsequent calls are allowed during the same conversation.

        Returns:
            dict: Transcription result.
            None: No speech detected within the idle timeout.
        """

        self.start()

        subscription = self._subscription
        endpoint = self._endpoint
        stt = self._stt
        stt_registry = self._stt_registry

        if subscription is None or endpoint is None:
            raise RuntimeError("VoiceEngine initialization incomplete")

        # First conversation turn must be activated by the wake word.
        if not self._wake_detected and not self._conversation_active:
            raise RuntimeError(
                "Wake word must be detected before starting a conversation"
            )

        # Consume the wake activation exactly once.
        if self._wake_detected:
            self._wake_detected = False
            self._conversation_active = True

        print("[LISTEN] Listening...")

        # Every conversation turn starts with a clean endpoint detector.
        endpoint.reset()
        if self._echo_canceller is not None:
            self._echo_canceller.set_tts_active(False)
        if self._speaker_gate is not None:
            self._speaker_gate.set_tts_active(False)

        # Start the inactivity timer after VESPER is ready to listen.
        listen_started = time.monotonic()
        aec_ms = 0.0
        denoise_ms = 0.0

        while not self._closed:

            # IMPORTANT:
            # Check timeout on EVERY iteration, not only when chunk is None.
            # The microphone continuously produces audio chunks, including silence.
            #
            # We only apply this timeout before speech detection activates.
            # Once speech starts, endpoint detection manages the utterance.
            if (
                not endpoint.is_speaking
                and time.monotonic() - listen_started
                >= self.config.speech_start_timeout_seconds
            ):

                print(
                    "[SLEEP] No speech detected for "
                    f"{self.config.speech_start_timeout_seconds:.0f} seconds. "
                    "Returning to wake-word mode."
                )

                self._conversation_active = False
                return None

            chunk = subscription.get(timeout=0.25)

            # A timeout from the queue simply means no block was available.
            # The main inactivity timer is checked again on the next iteration.
            if chunk is None:
                continue

            if chunk.overflow_before_capture:
                logger.warning(
                    "Microphone input overflow during speech capture"
                )

            raw_samples = chunk.samples
            raw_rms, raw_peak, raw_n, raw_clip = _audio_stats(raw_samples)
            samples = raw_samples
            if self._echo_canceller is not None:
                stage_started = time.perf_counter()
                samples = self._echo_canceller.process(samples)
                aec_ms += (time.perf_counter() - stage_started) * 1000
            aec_rms, aec_peak, _, _ = _audio_stats(samples)
            if self._noise_suppressor is not None:
                stage_started = time.perf_counter()
                samples = self._noise_suppressor.process(samples)
                denoise_ms += (time.perf_counter() - stage_started) * 1000
            ns_rms, ns_peak, _, _ = _audio_stats(samples)
            if self._speaker_gate is not None:
                samples = self._speaker_gate.process(samples)
            sg_rms, sg_peak, _, _ = _audio_stats(samples)

            segment = endpoint.process(samples)

            if segment is None:
                continue

            if segment.audio.size == 0:
                continue

            seg_rms, seg_peak, seg_n, seg_clip = _audio_stats(segment.audio)
            logger.info(
                "Audio pipeline stats | trailing_block(raw_rms=%.5f aec_rms=%.5f "
                "ns_rms=%.5f sg_rms=%.5f) | utterance(samples=%d dur=%.2fs "
                "seg_rms=%.5f seg_peak=%.5f seg_clip=%d)",
                raw_rms, aec_rms, ns_rms, sg_rms,
                seg_n, segment.duration_seconds, seg_rms, seg_peak, seg_clip,
            )

            print(
                f"[STT] Transcribing {segment.duration_seconds:.2f}s "
                f"utterance ({segment.ended_by})..."
            )

            wait_ms = (time.monotonic() - listen_started) * 1000
            stt_started = time.perf_counter()
            speaker_accepted = (
                self._speaker_gate is None
                or self._speaker_gate.accepts_utterance(segment.audio)
            )
            logger.info(
                "Speaker gate decision | accepted=%s stt_registry=%s",
                speaker_accepted,
                stt_registry.selected_name() if stt_registry is not None else "none",
            )

            if speaker_accepted:
                if stt_registry is not None:
                    try:
                        result = stt_registry.transcribe(segment.audio)
                    except NoProviderSelectedError:
                        result = None
                elif stt is not None:
                    result = stt.transcribe(segment.audio)
                else:
                    result = None
            else:
                result = None
            stt_ms = (time.perf_counter() - stt_started) * 1000
            active_stages = []
            if self._echo_canceller is not None and self._echo_canceller.is_active:
                active_stages.append("aec")
            if (
                self._echo_canceller is not None
                and self._echo_canceller.is_active
                and self._echo_canceller.has_noise_suppression
            ):
                active_stages.append("webrtc_ns")
            if self._noise_suppressor is not None and self._noise_suppressor.is_active:
                active_stages.append("webrtc_ns")
            if self._speaker_gate is not None:
                active_stages.append("speaker_gate")
                if self._speaker_gate.is_verification_active:
                    active_stages.append("speaker_verify")
            active_stages.extend(("turn_detector", "stt"))
            logger.info(
                "Voice turn | aec_ms=%.2f denoise_ms=%.2f wait_ms=%.2f "
                "stt_ms=%.2f active_stages=%s",
                aec_ms,
                denoise_ms,
                wait_ms,
                stt_ms,
                ",".join(active_stages),
            )

            if result is None:
                print("[STT] No speech recognized.")

                # Keep conversation active so the user can try again.
                return {"text": ""}

            payload = result if isinstance(result, dict) else result.to_dict()

            routing = payload.get("routing")
            if isinstance(routing, dict):
                logger.info(
                    "STT turn | provider=%s model=%s language=%s mode=%s "
                    "offline=%s fallback=%s",
                    routing.get("provider", ""),
                    routing.get("model", ""),
                    routing.get("language", ""),
                    routing.get("mode", ""),
                    routing.get("offline", True),
                    routing.get("fallback_used", False),
                )

            print(
                f"[STT] {payload.get('device', 'unknown')} | "
                f"{payload.get('processing_seconds', 0.0):.2f}s"
            )

            return payload

        self._conversation_active = False
        return None

    # --------------------------------------------------
    # PREPARE NEXT CONVERSATION TURN
    # --------------------------------------------------

    def prepare_for_next_turn(self) -> None:
        """
        Clean microphone audio after EDITH finishes speaking.

        Piper playback is captured by the continuously running microphone.
        We therefore perform two cleanup passes:

        1. Discard audio already captured during TTS playback.
        2. Wait for the remaining acoustic echo/reverberation to settle.
        3. Discard audio captured during that settling period.

        This prevents EDITH's previous response from becoming the next
        user's input.
        """

        if not self._conversation_active:
            return

        subscription = self._subscription

        if subscription is None:
            return

        if self._echo_canceller is not None:
            self._echo_canceller.set_tts_active(True)
        if self._speaker_gate is not None:
            self._speaker_gate.set_tts_active(True)
        if self._endpoint is not None:
            self._endpoint.set_tts_active(True)

        # First pass: remove audio accumulated during Piper playback.
        first_discard = subscription.discard_pending()

        # Allow the final sound from the speakers to decay before listening.
        # This is a settling period, not a delay during speech recognition.
        tts_tail_seconds = 0.5
        try:
            time.sleep(tts_tail_seconds)
        finally:
            if self._echo_canceller is not None:
                self._echo_canceller.set_tts_active(False)
            if self._speaker_gate is not None:
                self._speaker_gate.set_tts_active(False)
                self._speaker_gate.reset_noise_floor()
            if self._endpoint is not None:
                self._endpoint.set_tts_active(False)
                self._endpoint.reset()

        # Second pass: remove audio captured during acoustic settling.
        second_discard = subscription.discard_pending()

        logger.debug(
            "TTS cleanup complete | First discard: %d | "
            "Second discard: %d | Settling: %.2fs",
            first_discard,
            second_discard,
            tts_tail_seconds,
        )

        print("[LISTEN] Microphone ready for next user turn.")

    def return_to_wake_word_mode(self) -> None:
        """End the active conversation and clear audio before wake detection."""

        if not self._conversation_active:
            return

        subscription = self._subscription
        wake_adapter = self._wake_adapter

        if subscription is None or wake_adapter is None:
            raise RuntimeError("VoiceEngine initialization incomplete")

        subscription.discard_pending()

        if self._endpoint is not None:
            self._endpoint.reset()

        wake_adapter.reset()
        self._wake_detected = False
        self._conversation_active = False

    def hibernate(self) -> None:
        """Release the cached STT model while preserving wake-word monitoring."""

        if self._closed:
            raise RuntimeError("VoiceEngine is closed")

        if self._conversation_active or self._wake_detected:
            raise RuntimeError(
                "VoiceEngine must be idle before hibernation"
            )

        if getattr(self, "_stt", None) is not None:
            self._stt.close()

        stt_registry = getattr(self, "_stt_registry", None)
        if stt_registry is not None:
            stt_registry.close_all()

        logger.info(
            "Whisper model cache released; microphone and wake monitor remain active"
        )

    # --------------------------------------------------
    # STATUS
    # --------------------------------------------------

    def get_stats(self) -> dict:

        if self._audio_service is None:
            return {"started": False}

        return self._audio_service.get_stats()

    # --------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------

    def close(self) -> None:

        if self._closed:
            return

        self._closed = True

        self._conversation_active = False
        self._wake_detected = False

        if self._subscription is not None:

            self._subscription.close()

            self._subscription = None

        if (
            self._audio_service is not None
            and self._owns_audio_service
        ):

            self._audio_service.stop()

        if getattr(self, "_stt", None) is not None:
            self._stt.close()

        stt_registry = getattr(self, "_stt_registry", None)
        if stt_registry is not None:
            stt_registry.close_all()

        if self._loopback is not None:
            self._loopback.close()
            self._loopback = None

        self._started = False

        logger.info("EDITH Voice Engine v2 stopped")
