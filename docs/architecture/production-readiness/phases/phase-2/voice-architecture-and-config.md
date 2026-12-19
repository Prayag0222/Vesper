# VESPER Voice Architecture & Configuration Audit

## Provider Connection Map

```
Microphone (16 kHz)
  → AudioInputService (app/voice_v2/core/audio_input.py)
  → EchoCanceller (app/voice_v2/processing/aec_processor.py)        [AUDIO_AEC_ENABLED, AUDIO_AEC_LOOPBACK_ENABLED]
  → NoiseSuppressor (app/voice_v2/processing/denoiser.py)            [AUDIO_DENOISER_MODE]
  → SpeakerGate (app/voice_v2/processing/speaker_gate.py)            [AUDIO_SPEAKER_FILTER_ENABLED, AUDIO_AGC_*]
  → SileroVAD + AdaptiveEndpointDetector                             [AUDIO_VAD_*]
  → STTProviderRegistry (app/voice/providers/registry.py)
      ← HybridVoiceRouter (app/voice/providers/routing.py)           [VOICE_ROUTING_MODE, VOICE_PREFERRED_STT_PROVIDER, VOICE_STT_PRIORITY]
      → IndicTranscribeProvider (indic-transcribe-flex)              [CPU OpenVINO INT8]

LLM Response (edith.respond_stream)
  → extract_speech_chunks (sentence/phrase boundary)
  → speech_queue → TextToSpeech.speak_stream (app/voice/tts.py)
  → TTSProviderRegistry (app/voice/providers/registry.py)
      ← HybridVoiceRouter (app/voice/providers/routing.py)           [VOICE_ROUTING_MODE, VOICE_ALLOW_CLOUD_FALLBACK, VOICE_PREFERRED_TTS_PROVIDER, VOICE_TTS_PRIORITY, VOICE_PREFERRED_LANGUAGE]
      → Selected TTS Provider:
          - PiperProvider ("piper-en", "piper-hi")                   [local offline ONNX]
          - PocketHindiProvider ("pocket-hindi")                     [local offline CPU]
          - EdgeTTSProvider ("edge-tts")                             [HYBRID_TTS_ONLINE_ENABLED, ONLINE_TTS_*]
  → sounddevice.OutputStream (22050 Hz mono float32)
```

## Answers to Configuration & Provider Audit Questions

1. **Where is hybrid voice mode enabled/disabled?** `VOICE_ROUTING_MODE` (`offline-only`, `local-preferred`, `cloud-allowed`) in `app/core/config.py`, plus `HYBRID_TTS_ONLINE_ENABLED` for `EdgeTTSProvider`.
2. **Which environment variables control it?** `VOICE_ROUTING_MODE`, `VOICE_ALLOW_CLOUD_FALLBACK`, `HYBRID_TTS_ONLINE_ENABLED`, `VOICE_PREFERRED_STT_PROVIDER`, `VOICE_PREFERRED_TTS_PROVIDER`, `VOICE_STT_PRIORITY`, `VOICE_TTS_PRIORITY`, `VOICE_PREFERRED_LANGUAGE`.
3. **What does each routing mode do?**
   - `offline-only`: blocks all cloud (`offline=False`) providers, including fallback, and blocks `EdgeTTSProvider` at the provider boundary.
   - `local-preferred` (default): ranks healthy local providers first; uses cloud fallback only if `VOICE_ALLOW_CLOUD_FALLBACK=true`.
   - `cloud-allowed`: permits cloud providers without making them mandatory; preference, priority, and language compatibility govern ordering, with local fallback on failure.
4. **Where is the active STT provider selected?** `build_default_stt_registry()` (`app/voice/providers/registry.py`) + `HybridVoiceRouter.rank_stt_candidates()`.
5. **Where is the active TTS provider selected?** `build_default_tts_registry()` (`app/voice/providers/registry.py`) + `HybridVoiceRouter.rank_tts_candidates()`.
6. **Is Whisper installed, registered, enabled, available and selectable?** No. Whisper is not registered in `STTProviderRegistry`.
7. **Why does the application still display the instruction about releasing the Whisper model?** Legacy startup print in `app/main.py` (`Say 'hibernate' to release the Whisper model.`).
8. **Is Indic-Transcribe-Flex the actual production STT provider?** Yes (`IndicTranscribeProvider`, `indic-transcribe-flex`).
9. **Which TTS providers are registered?** `piper-en`, `piper-hi`, `pocket-hindi`, and `edge-tts`.
10. **Are Piper, Edge TTS and Pocket Hindi connected to production routing?** Yes, all are registered in `build_default_tts_registry()` and routed by `HybridVoiceRouter`.
11. **Which providers require API keys?** None of the current voice providers (`IndicTranscribeProvider`, `PiperProvider`, `PocketHindiProvider`, `EdgeTTSProvider`) require API keys.
12. **Which required environment variables are missing?** None for local offline operation; defaults preserve local behavior.
13. **Provider status**: See matrix below.
14. **Can you switch providers without modifying protected Core code?** Yes, via `VOICE_PREFERRED_STT_PROVIDER`, `VOICE_PREFERRED_TTS_PROVIDER`, `VOICE_STT_PRIORITY`, `VOICE_TTS_PRIORITY`, `VOICE_ROUTING_MODE`, and `STTProviderRegistry`/`TTSProviderRegistry` APIs.
15. **Are provider configuration and model configuration unnecessarily duplicated?** Piper default paths are defined once in `app/voice/providers/registry.py` and reused by `app/voice/tts.py`; all provider contracts live in `app/voice/providers/contracts.py`; all concrete adapters live in `app/voice/providers/adapters.py`; shared registry lifecycle logic is consolidated in `BaseProviderRegistry` (`app/voice/providers/registry.py`); all other settings are centralized in `app/core/config.py`.

## Provider Capability & Status Matrix

| Provider | Kind | Registered | Enabled (default) | Selected (default) | Healthy | Tested Live |
|---|---|---|---|---|---|---|
| `indic-transcribe-flex` | STT | Yes | Yes | Yes | Yes | **Yes** (2s mic, 0.193s) |
| `piper-en` | TTS | Yes (if `.onnx` exists) | Yes | Yes (`local-preferred`) | Yes (if `.onnx` exists) | Mocked |
| `piper-hi` | TTS | Yes (if `.onnx` exists) | Yes | On HI/mixed text | Yes (if `.onnx` exists) | Mocked |
| `pocket-hindi` | TTS | Yes | Yes | Fallback | Depends on `pocket_tts` + dir | Mocked |
| `edge-tts` | TTS (cloud) | Yes | Gated on `HYBRID_TTS_ONLINE_ENABLED` | Only in `cloud-allowed` | Requires network | Mocked |

## Environment-Variable Inventory (Voice)

| Variable | Purpose | Default | Required | Reader | Provider |
|---|---|---|---|---|---|
| `VOICE_ROUTING_MODE` | Hybrid routing mode (`offline-only`, `local-preferred`, `cloud-allowed`) | `local-preferred` | Optional | `config.py` / `routing.py` | All STT/TTS |
| `VOICE_ALLOW_CLOUD_FALLBACK` | Allow cloud fallback in `local-preferred` mode | `false` | Optional | `config.py` / `routing.py` | All STT/TTS |
| `VOICE_PREFERRED_STT_PROVIDER` | Preferred STT provider name | `""` | Optional | `config.py` / `routing.py` | STT |
| `VOICE_PREFERRED_TTS_PROVIDER` | Preferred TTS provider name | `""` | Optional | `config.py` / `routing.py` | TTS |
| `VOICE_STT_PRIORITY` | Comma-separated STT priority list | `""` | Optional | `config.py` / `routing.py` | STT |
| `VOICE_TTS_PRIORITY` | Comma-separated TTS priority list | `""` | Optional | `config.py` / `routing.py` | TTS |
| `VOICE_PREFERRED_LANGUAGE` | Preferred language hint (`en`, `hi`, `mixed`) | `""` | Optional | `config.py` / `routing.py` | STT/TTS |
| `HYBRID_TTS_ONLINE_ENABLED` | Enable/disable cloud `edge-tts` adapter | `true` | Optional | `config.py` / `edge_tts_adapter.py` | `edge-tts` |
| `ONLINE_TTS_ENGLISH_VOICE` | Edge TTS English voice | `en-US-AriaNeural` | Optional | `config.py` / `edge_tts_adapter.py` | `edge-tts` |
| `ONLINE_TTS_HINDI_VOICE` | Edge TTS Hindi voice | `hi-IN-SwaraNeural` | Optional | `config.py` / `edge_tts_adapter.py` | `edge-tts` |
| `ONLINE_TTS_TIMEOUT_SECONDS` | Edge TTS request timeout (s) | `8` | Optional | `config.py` / `edge_tts_adapter.py` | `edge-tts` |
