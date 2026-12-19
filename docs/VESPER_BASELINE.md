# VESPER Authoritative Baseline

This document describes the **actual current VESPER codebase** following codebase cleanup and consolidation. Repository source code and verified tests are authoritative.

---

## 1. What VESPER Currently Is

VESPER is an offline-first, hybrid-capable Windows desktop voice assistant (evolved from EDITH) with:
- Continuous wake-word listening (`hey_vesper.onnx` via OpenWakeWord)
- Multi-stage audio preprocessing (AEC, DeepFilterNet/RNNoise denoiser, AGC, speaker gate, Silero VAD, adaptive endpointing)
- Modular STT and TTS provider registries with policy-driven hybrid routing (`offline-only`, `local-preferred`, `cloud-allowed`)
- Local LLM execution via Ollama (`edith:latest` default) with optional cloud providers (`ONLINE_API_*`, `GEMINI_API_KEY`)
- SQLite-backed conversational, structured, and vector memory with background worker persistence/extraction
- Governed tool execution (filesystem, system, Windows UIA, browser automation via Playwright, MCP bridge) and extensions
- Desktop UI (`pywebview` + React/Vite `edith-ui` + `pystray` system tray)

---

## 2. Current Architecture & Subsystem Responsibilities

| Subsystem | Location | Responsibility |
|---|---|---|
| **Core & Lifecycle** | `app/core/` | Assistant orchestration (`assistant.py`), config (`config.py`), commands (`commands.py`), lifecycle/hibernation (`lifecycle.py`, `lifecycle_models.py`), event bus (`events.py`), runtime state (`runtime_state.py`), personality (`personality/`) |
| **Voice Pipeline (v2)** | `app/voice_v2/` | Persistent 16 kHz mic capture (`core/audio_input.py`), loopback (`core/loopback_input.py`), AEC/denoiser/speaker gate (`processing/`), Silero VAD & adaptive endpointing (`detection/`), wake-word adapter (`integration/`), Indic-Transcribe-Flex STT (`recognition/stt_engine.py`, `indic_model_manager.py`), `VoiceEngine` (`engine.py`) |
| **Voice Providers & TTS** | `app/voice/` | Contracts (`providers/contracts.py`), adapters (`providers/adapters.py`: `IndicTranscribeProvider`, `PiperProvider`, `PocketHindiProvider`, `EdgeTTSProvider`), registries & startup factories (`providers/registry.py`: `BaseProviderRegistry`, `STTProviderRegistry`, `TTSProviderRegistry`, `build_default_stt_registry`, `build_default_tts_registry`), hybrid policy router (`providers/routing.py`), streaming `TextToSpeech` (`tts.py`), `text_normalizer.py`, `wake_word.py`, `task_classifier.py` |
| **Voice Legacy (v1)** | `app/voice/` | Legacy Whisper v1 modules (`stt.py`, `adaptive_engine.py`, `audio.py`, `cuda_runtime.py`, `model_manager.py`, `noise_suppression.py`, `vad.py`) — not wired in `app/main.py`, retained for `test_voice_processing.py` compatibility |
| **LLM & Model Mgmt** | `app/llm/`, `llm/` | `OllamaClient` (`app/llm/client.py`), `online_client.py`, `ModelManager` (`model_manager.py`), `ModelCatalog` (`model_catalog.py`), `ProviderManager` (`provider_manager.py`), `ProviderRecovery` (`provider_recovery.py`), `FailoverOrchestrator` (`failover_orchestrator.py`) |
| **Memory** | `app/memory/` | SQLite schema v16 (`database.py`), `MemoryService` (`service.py`), `MemoryManager` (`manager.py`), `MessageStore` (`message_store.py`), `MemoryExtractor` (`extractor.py`), `VectorStore` (`vector_store.py`), `StructuredMemoryStore` (`structured_store.py`), `BackgroundMemoryWorker` (`workers/`) |
| **Agents & Planning** | `app/agents/`, `app/planning/` | `Planner`, `ExecutionEngine`, `Verifier`, `Agent`, `PlanContracts`, `PlanningService`, `file_organization.py` |
| **Tools & Extensions** | `app/tools/`, `app/extensions/` | `ToolRegistry` & `ToolOrchestrator` (`registry.py`, `orchestrator.py`), permissions (`permissions.py`), atomic filesystem (`filesystem/`), `browser_automation.py`, `windows_uia.py`, `system_tools.py`, `mcp_bridge.py`, `ExtensionManager` (`extensions/registry/manager.py`) |
| **Environment, Knowledge, Experience, Proactive, User Model** | `app/environment/`, `app/knowledge/`, `app/experience/`, `app/proactive/`, `app/user_model/`, `app/adaptation/`, `app/remote/`, `app/integrations/` | Context discovery, document ingestion/retrieval, experience traces/learning, proactive consent & worker, user model store, adaptation, remote access, integrations |
| **UI** | `app/ui/`, `edith-ui/` | `EdithDesktopWindow` (`desktop_window.py`), `EdithUIController` (`state_manager.py`), `EdithSystemTray` (`system_tray.py`), React/Vite orb frontend (`edith-ui/`) |

---

## 3. Application Entry Points

- **Primary Python entry point**: `app/main.py` (`python -m app.main`)
- **Windows launchers**: `Start_EDITH.bat`, `start_edith.vbs`
- **UI build**: `edith-ui/` (`npm ci && npm run build` produces `edith-ui/dist/`)

---

## 4. Voice Pipeline & Provider Architecture

```text
Microphone (16 kHz mono float32, 20 ms blocks)
  -> AudioInputService (app/voice_v2/core/audio_input.py)
  -> WakeWordAdapter (app/voice_v2/integration/wake_word_adapter.py -> app/voice/wake_word.py)
  -> EchoCanceller -> NoiseSuppressor -> SpeakerGate (app/voice_v2/processing/)
  -> SileroVAD + AdaptiveEndpointDetector (app/voice_v2/detection/)
  -> STTProviderRegistry (app/voice/providers/registry.py, inherits BaseProviderRegistry)
      <- HybridVoiceRouter (app/voice/providers/routing.py)
      -> IndicTranscribeProvider (indic-transcribe-flex, CPU OpenVINO INT8)
  -> EdithAssistant / LLM (app/core/assistant.py -> app/llm/)
  -> extract_speech_chunks -> speech_queue -> TextToSpeech.speak_stream (app/voice/tts.py)
  -> TTSProviderRegistry (app/voice/providers/registry.py, inherits BaseProviderRegistry)
      <- HybridVoiceRouter (app/voice/providers/routing.py)
      -> Selected TTS Provider:
          - PiperProvider ("piper-en", "piper-hi") [local offline ONNX]
          - PocketHindiProvider ("pocket-hindi")   [local offline CPU]
          - EdgeTTSProvider ("edge-tts")           [cloud, gated on HYBRID_TTS_ONLINE_ENABLED]
  -> sounddevice.OutputStream (22050 Hz mono float32)
```

### Provider Configuration & Switching
- `BaseProviderRegistry` (`app/voice/providers/registry.py`) provides shared thread-safe `register`, `unregister`, `enable`, `disable`, `select`, `selected`, `selected_name`, `list`, `health_check_all`, `close_all`, and exceptions (`ProviderNotFoundError`, `ProviderNotEnabledError`, `NoProviderSelectedError`).
- `build_default_stt_registry()` and `build_default_tts_registry()` (`app/voice/providers/registry.py`) wire the default providers at startup without hardcoding concrete engines in Core.
- Piper default paths (`DEFAULT_ENGLISH_PIPER_PATH` and `DEFAULT_HINDI_PIPER_PATH`) are defined once in `app/voice/providers/registry.py` and referenced by `TextToSpeech` (`app/voice/tts.py`).

### Hybrid Routing Behavior
Controlled by `VoiceRoutingPolicy.from_settings()`:
- `offline-only`: Blocks all cloud (`offline=False`) providers, including fallback; `EdgeTTSProvider` also enforces this at the provider boundary.
- `local-preferred` (default): Ranks healthy local providers first; cloud fallback is used only when `VOICE_ALLOW_CLOUD_FALLBACK=true`.
- `cloud-allowed`: Permits cloud providers alongside local providers; preference, priority, and language compatibility govern ordering, with local fallback on failure.
- Every routed turn records a `RoutingDecision` (`last_decision` and `result["routing"]` for STT). No silent cloud fallback occurs.

---

## 5. Key Environment Variables (`app/core/config.py`)

| Variable | Default | Purpose |
|---|---|---|
| `EDITH_DB_PATH` | `D:/Edith_Data/edith_memory.db` | SQLite memory database path |
| `VESPER_APP_NAME` / `EDITH_APP_NAME` | `VESPER` | Application display name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `edith:latest` | Default local LLM |
| `OLLAMA_KEEP_ALIVE` | `45s` | Ollama model keep-alive |
| `EDITH_EXTRACTION_MODEL` | `OLLAMA_MODEL` | Dedicated memory extraction model |
| `HYBRID_ONLINE_ENABLED` | `true` | Enable cloud LLM client |
| `ONLINE_API_BASE_URL` / `ONLINE_API_KEY` / `ONLINE_MODEL` | `""` | Primary cloud LLM endpoint |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | `""` / `gemini-3.8-flash` | Secondary Gemini API client |
| `VOICE_ROUTING_MODE` | `local-preferred` | `offline-only`, `local-preferred`, or `cloud-allowed` |
| `VOICE_ALLOW_CLOUD_FALLBACK` | `false` | Allow cloud fallback in `local-preferred` |
| `VOICE_PREFERRED_STT_PROVIDER` / `VOICE_PREFERRED_TTS_PROVIDER` | `""` | Preferred provider name |
| `VOICE_STT_PRIORITY` / `VOICE_TTS_PRIORITY` | `""` | Comma-separated provider priority |
| `VOICE_PREFERRED_LANGUAGE` | `""` | Language hint (`en`, `hi`, `mixed`) |
| `HYBRID_TTS_ONLINE_ENABLED` | `true` | Enable/disable `edge-tts` adapter |
| `ONLINE_TTS_ENGLISH_VOICE` / `ONLINE_TTS_HINDI_VOICE` | `en-US-AriaNeural` / `hi-IN-SwaraNeural` | Edge TTS voices |
| `WAKE_WORD_MODEL_PATH` | `D:\Edith\models\wakeword\hey_vesper.onnx` | OpenWakeWord ONNX model |
| `AUDIO_DENOISER_MODE` | `deepfilternet` | `deepfilternet`, `rnnoise`, or `off` |
| `AUDIO_AEC_ENABLED` / `AUDIO_SPEAKER_FILTER_ENABLED` / `AUDIO_AGC_ENABLED` | `true` | Audio preprocessing stages |

---

## 6. Testing & Benchmarking

### Unit & Subsystem Tests (Offline / No Hardware)
```powershell
.\.venv\Scripts\python.exe -m pytest app/voice_v2/tests/ --ignore=app/voice_v2/tests/test_microphone.py --ignore=app/voice_v2/tests/manual_microphone_test.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_stt_provider_registry.py tests/test_tts_provider_registry.py tests/test_hybrid_voice_routing.py tests/test_voice_registry_wiring.py tests/test_voice_stt_compat.py tests/test_voice_engine_sleep.py tests/test_streaming_tts_pipeline.py tests/test_cancellation_lifecycle.py -q
```

### Hardware, Live-Network & Script-Style Tests (Excluded from headless CI)
- Microphone / speaker hardware: `tests/test_real_microphone.py`, `tests/test_voices.py`, `tests/test_tts.py`, `tests/test_tts_speech_progress.py`, `app/voice_v2/tests/test_microphone.py`, `app/voice_v2/tests/manual_microphone_test.py`
- Heavy model / CUDA / STT audio-file scripts: `tests/test_cuda_whisper.py`, `tests/test_stt_gtcrn.py`, `tests/test_stt_original.py`, `tests/test_indic_stt.py`, `tests/test_voice_engine.py`
- Live browser verification: `tests/test_t076_browser_live_verification.py`
- Script-style DB init test: `tests/test_database.py` (runs `initialize_database()` at import time)

### Benchmarks
Kept separate from normal test runs:
- `tests/edith_voice_benchmark.py`
- `tests/benchmark_direct_playwright.py`
- `docs/architecture/production-readiness/phases/phase-2/benchmark_piper_tts.py`
- `docs/architecture/production-readiness/phases/phase-2/benchmark_production_stt.py`

---

## 7. Known Defects & Verification Gaps

- See [docs/architecture/production-readiness/defect-register.md](architecture/production-readiness/defect-register.md) for the tracked defect register (D-01 through D-10) and open Phase 1–7 reliability items.
- **Verification gaps**: Live `piper-en` / `piper-hi` / `pocket-hindi` / `edge-tts` audio playback, live microphone wake-word + continuous conversation, and live browser/cloud LLM calls require local hardware/models or external network access not available in headless sandbox runs.
