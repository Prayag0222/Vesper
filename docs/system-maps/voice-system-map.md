# Voice System — End-to-End Map, File Connections & Debug Guide

## 1. End-to-End Voice Flow (Start to Finish)

```mermaid
flowchart TD
    M[app/main.py<br/>Startup & Voice Loop] --> F1[app/voice/providers/registry.py<br/>build_default_stt_registry & build_default_tts_registry]
    F1 --> CFG1[models/stt/stt_models.json + .env]
    F1 --> CFG2[models/tts/tts_models.json + .env]

    subgraph "Input & Listening (app/voice_v2)"
        MIC[Microphone 16 kHz] --> AI[app/voice_v2/core/audio_input.py<br/>AudioInputService]
        SPK[Speaker Loopback] --> LB[app/voice_v2/core/loopback_input.py<br/>LoopbackInput]
        AI --> WW[app/voice_v2/integration/wake_word_adapter.py<br/>-> app/voice/wake_word.py]
        AI --> AEC[app/voice_v2/processing/aec_processor.py<br/>EchoCanceller]
        LB --> AEC
        AEC --> DEN[app/voice_v2/processing/denoiser.py<br/>DeepFilterNet / RNNoise]
        DEN --> SG[app/voice_v2/processing/speaker_gate.py<br/>SpeakerGate + AGC]
        SG --> VAD[app/voice_v2/detection/silero_vad.py<br/>+ endpoint_detector.py]
        VAD --> VE[app/voice_v2/engine.py<br/>VoiceEngine.listen]
    end

    subgraph "Hybrid STT (app/voice/providers)"
        VE --> STTR[app/voice/providers/registry.py<br/>STTProviderRegistry]
        STTR <--> RTR[app/voice/providers/routing.py<br/>HybridVoiceRouter]
        STTR -->|1st in cloud-allowed| OSTT[app/voice/providers/adapters.py<br/>OnlineSTTProvider - Groq Whisper]
        STTR -->|Fallback / offline| ISTT[app/voice/providers/adapters.py<br/>IndicTranscribeProvider]
        ISTT --> STE[app/voice_v2/recognition/stt_engine.py<br/>-> indic_model_manager.py]
    end

    STTR -->|User text| BRAIN[app/core/assistant.py<br/>EdithAssistant.respond_stream]

    subgraph "Hybrid TTS & Playback (app/voice)"
        BRAIN --> CHUNK[app/main.py<br/>extract_speech_chunks -> speech_queue]
        CHUNK --> TTS[app/voice/tts.py<br/>TextToSpeech.speak_stream]
        TTS --> NORM[app/voice/text_normalizer.py]
        TTS --> TTSR[app/voice/providers/registry.py<br/>TTSProviderRegistry]
        TTSR <--> RTR
        TTSR -->|1st in cloud-allowed| ETTS[adapters.py: EdgeTTSProvider]
        TTSR -->|Fallback / offline| PTTS[adapters.py: PiperProvider / PocketHindiProvider]
        ETTS --> OUT[sounddevice.OutputStream 22050 Hz]
        PTTS --> OUT
    end
```

---

## 2. File-to-File Connections

| Layer | File | Connects To | Role |
|---|---|---|---|
| **Entry & Loop** | [app/main.py](file:///d:/Edith/app/main.py) | `VoiceEngine`, `TextToSpeech`, `build_default_stt_registry()`, `build_default_tts_registry()` | Starts audio loop, handles wake/listen/sleep/hibernate, streams LLM chunks to `speech_queue` |
| **Audio Capture** | [app/voice_v2/core/audio_input.py](file:///d:/Edith/app/voice_v2/core/audio_input.py) | `sounddevice.InputStream`, `audio_buffer.py`, `audio_device.py` | Single persistent 16 kHz mono float32 mic stream (20 ms blocks) |
| **Echo & Loopback** | [app/voice_v2/core/loopback_input.py](file:///d:/Edith/app/voice_v2/core/loopback_input.py), [aec_processor.py](file:///d:/Edith/app/voice_v2/processing/aec_processor.py) | `VoiceEngine` | Captures speaker output & cancels echo during playback |
| **Wake Word** | [app/voice_v2/integration/wake_word_adapter.py](file:///d:/Edith/app/voice_v2/integration/wake_word_adapter.py) | [app/voice/wake_word.py](file:///d:/Edith/app/voice/wake_word.py), `models/wakeword/hey_vesper.onnx` | Detects `"Hey VESPER"` on raw 16 kHz blocks |
| **Denoise & Gate** | [denoiser.py](file:///d:/Edith/app/voice_v2/processing/denoiser.py), [speaker_gate.py](file:///d:/Edith/app/voice_v2/processing/speaker_gate.py), [resampler.py](file:///d:/Edith/app/voice_v2/processing/resampler.py) | `VoiceEngine`, `audio_processor.py` | DeepFilterNet/RNNoise suppression, AGC, optional voiceprint gate |
| **VAD & Endpointing** | [silero_vad.py](file:///d:/Edith/app/voice_v2/detection/silero_vad.py), [endpoint_detector.py](file:///d:/Edith/app/voice_v2/detection/endpoint_detector.py) | `VoiceEngine` | Detects speech start & adaptive end-of-utterance silence |
| **Voice Orchestrator** | [app/voice_v2/engine.py](file:///d:/Edith/app/voice_v2/engine.py) | `STTProviderRegistry` | Owns `wait_for_wake_word()`, `listen()`, `return_to_wake_word_mode()`, `hibernate()` |
| **Provider Contracts** | [app/voice/providers/contracts.py](file:///d:/Edith/app/voice/providers/contracts.py) | `adapters.py`, `registry.py` | Defines `STTCapabilities`, `STTProvider`, `TTSCapabilities`, `TTSProvider` |
| **Adapters** | [app/voice/providers/adapters.py](file:///d:/Edith/app/voice/providers/adapters.py) | `stt_engine.py`, `httpx`, `piper`, `pocket_tts`, `edge_tts` | `OnlineSTTProvider`, `IndicTranscribeProvider`, `PiperProvider`, `PocketHindiProvider`, `EdgeTTSProvider` |
| **Registries & Factories** | [app/voice/providers/registry.py](file:///d:/Edith/app/voice/providers/registry.py) | `models/stt/stt_models.json`, `models/tts/tts_models.json`, `routing.py` | `BaseProviderRegistry`, `STTProviderRegistry`, `TTSProviderRegistry`, `build_default_*_registry()` |
| **Hybrid Router** | [app/voice/providers/routing.py](file:///d:/Edith/app/voice/providers/routing.py) | `app/core/config.py` | Ranks providers by `VOICE_ROUTING_MODE`, priority, language, and health |
| **Local STT Engine** | [app/voice_v2/recognition/stt_engine.py](file:///d:/Edith/app/voice_v2/recognition/stt_engine.py) | `indic_model_manager.py`, `app/voice/task_classifier.py` | Indic-Transcribe-Flex OpenVINO INT8 inference on CPU |
| **TTS Engine** | [app/voice/tts.py](file:///d:/Edith/app/voice/tts.py) | `TTSProviderRegistry`, `text_normalizer.py`, `sounddevice` | Producer-consumer streaming queue with cancellation & resampling |

---

## 3. Where to Change Settings & Models

| What You Want to Change | File to Edit |
|---|---|
| Enable/disable online STT or change STT API key/model | [.env](file:///d:/Edith/.env) (`HYBRID_STT_ONLINE_ENABLED`, `ONLINE_STT_API_KEY`, `ONLINE_STT_MODEL`, `VOICE_STT_PRIORITY`) |
| Add/reorder STT models | [models/stt/stt_models.json](file:///d:/Edith/models/stt/stt_models.json) |
| Enable/disable online TTS or change English/Hindi voices | [.env](file:///d:/Edith/.env) (`VOICE_ROUTING_MODE`, `HYBRID_TTS_ONLINE_ENABLED`, `ONLINE_TTS_ENGLISH_VOICE`, `ONLINE_TTS_HINDI_VOICE`, `VOICE_TTS_PRIORITY`) |
| Add/swap local Piper or TTS models | [models/tts/tts_models.json](file:///d:/Edith/models/tts/tts_models.json) |
| Wake word threshold / denoiser / VAD timings | [app/core/config.py](file:///d:/Edith/app/core/config.py) or `.env` (`WAKE_WORD_*`, `AUDIO_DENOISER_MODE`, `AUDIO_VAD_*`) |

---

## 4. Manual Debug Checklist

1. **No wake word detection**:
   - Check `WAKE_WORD_MODEL_PATH` exists (`models/wakeword/hey_vesper.onnx`).
   - Run standalone mic check: `.\.venv\Scripts\python.exe -m app.voice_v2.tests.test_microphone`.
2. **STT not transcribing or slow**:
   - Inspect `stt_registry.list()` and `stt_registry.last_decision` to see if `groq-whisper` ran or fell back to `indic-transcribe-flex`.
   - Check `HYBRID_STT_ONLINE_ENABLED`, `ONLINE_STT_API_KEY` (or `ONLINE_API_KEY`), and `VOICE_ROUTING_MODE`.
   - Verify `indic-ov/flex` exists for offline fallback.
3. **TTS sounds robotic or silent**:
   - Check `VOICE_ROUTING_MODE=cloud-allowed` and `HYBRID_TTS_ONLINE_ENABLED=true` in `.env` if expecting `edge-tts` (`en-US-AvaNeural` / `hi-IN-SwaraNeural`).
   - Inspect `tts_registry.last_decision` to see if `edge-tts` failed/timed out and fell back to `piper-en`/`piper-hi`.
4. **Run automated voice tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_stt_provider_registry.py tests/test_tts_provider_registry.py tests/test_hybrid_voice_routing.py tests/test_voice_registry_wiring.py tests/test_streaming_tts_pipeline.py app/voice_v2/tests/ --ignore=app/voice_v2/tests/test_microphone.py --ignore=app/voice_v2/tests/manual_microphone_test.py -q
   ```
