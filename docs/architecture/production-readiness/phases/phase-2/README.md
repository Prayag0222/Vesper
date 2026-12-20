# Phase 2 — Reliability & Optimization

**Status:** IN PROGRESS
**Branch:** `dev`
**Started:** 2026-12-19

This folder holds Phase 2 reports and subsystem documentation per the
`VESPER_Phase_2_Execution_Directive.txt` and `CLAUDE.md`.

## Workstreams

1. **Natural conversation, personality, contextual continuity** (not started)
2. **Persistent memory reliability and useful recall** (not started)
3. **Complete modular hybrid voice: STT, VAD, wake word, TTS, streaming, playback, interruption, offline operation, cloud fallback** (IN PROGRESS — highest priority)

## Audit findings (verified)

| Area | Production path | Key observation |
|------|----------------|-----------------|
| STT | `app/voice_v2/recognition/stt_engine.py` → `IndicTranscribeModelManager` | Indic-Transcribe-Flex OpenVINO INT8, CPU-explicit, no GPU fallback. Model files present on disk. |
| VAD / endpointing | `app/voice_v2/detection/silero_vad.py`, `endpoint_detector.py` | Silero VAD + adaptive endpoint detector with Smart Turn v3 hook. |
| Wake word | `app/voice/wake_word.py` (v1) + `app/voice_v2/integration/wake_word_adapter.py` | openwakeword ONNX `hey_vesper.onnx`; v2 engine uses `WakeWordAdapter`. |
| TTS | `app/voice/tts.py` | Piper Lessac (EN) + Priyamvada (HI), local/offline; `edge_tts` cloud fallback; `pocket-hindi`. |
| Memory | `app/memory/` | Background extraction/persistence/maintenance workers; bounded queues; verified shutdown (Phase 1). |
| Conversation | `app/core/assistant.py` | `VesperAssistant.respond_stream()`; direct path for short/greeting turns (no planner). |

## Verified defect (first slice)

**Voice providers are hardcoded; there is no provider registry or contracts layer.** Directive §Workstream 3.A requires a registry that lets an operator add, remove, enable, disable, select, and test STT/TTS providers without editing protected Core code. This blocks modular, replaceable voice providers and observable per-provider health.

## First slice completed: STT provider contracts + registry
- `app/voice/providers/contracts.py` — `STTProvider` protocol + `STTCapabilities` metadata.
- `app/voice/providers/registry.py` — `STTProviderRegistry` (register/unregister/enable/disable/select/list/health-check-all/transcribe delegation).
- `app/voice/providers/indic_adapter.py` — wraps production Indic-Transcribe-Flex engine as an `STTProvider`.
- `app/voice_v2/engine.py` — accepts optional `stt_registry`; `listen()` delegates to selected provider when present; fully backward compatible.
- `tests/test_stt_provider_registry.py` — 11 tests, all pass; fully mocked, no hardware.

## Second slice completed: TTS provider contracts + registry
- `app/voice/providers/tts_contracts.py` — `TTSProvider` protocol + `TTSCapabilities` metadata.
- `app/voice/providers/tts_registry.py` — `TTSProviderRegistry` (`register`/`unregister`/`enable`/`disable`/`select`/`list`/`health_check_all`/`synthesize`/`synthesize_with_fallback`/`close_all`).
- `app/voice/providers/piper_adapter.py` — Piper voice model as a local offline `TTSProvider` (EN Lessac, HI Priyamvada; lazy `piper` import).
- `app/voice/providers/edge_tts_adapter.py` — cloud edge-tts adapter gated on `HYBRID_TTS_ONLINE_ENABLED`.
- `app/voice/providers/pocket_hindi_adapter.py` — `PocketHindiProvider` local offline Hindi `TTSProvider` wrapping `pocket_tts`.
- `app/voice/tts.py` — `TextToSpeech` accepts optional `tts_registry`; `_produce_audio` delegates to `tts_registry.synthesize_with_fallback` using `getattr(self, "_tts_registry", None)` (preserving `object.__new__` test compatibility and existing cascade when no registry is supplied).
- `tests/test_tts_provider_registry.py` — 19 tests (registry CRUD/selection, `PiperProvider`, `EdgeTTSProvider`, `PocketHindiProvider`, bounded offline fallback without duplicate audio, and `TextToSpeech` integration); all pass (mocked, no hardware/network).
- `tests/test_tts_speech_progress.py` — 1 test passes (existing `TextToSpeech.speak_stream` regression verified).

## Verified (both slices)

Regression check: 33 tests pass across provider registry, memory extractor, and voice engine sleep suites. No regressions. Full 69-key regression suite passes.

## Third slice completed: memory extraction provider isolation
- `app/core/config.py` — added `EDITH_EXTRACTION_MODEL` and `EDITH_EXTRACTION_TIMEOUT_SECONDS` settings so extraction runs on its own explicit model with a bounded timeout (directive §2.10).
- `app/llm/client.py` — `generate_stream`/`generate_for_task` accept `explicit_model` and `timeout_seconds`; `explicit_model` forces Ollama routing so extraction never follows a conversation provider switch or lands on an online provider.
- `app/memory/extractor.py` — `MemoryExtractor` accepts `extraction_model`/`extraction_timeout_seconds` and passes them to `generate_for_task`.
- `app/memory/manager.py` — `MemoryManager` wires extraction settings from config into the extractor.
- `tests/test_memory_extraction_isolation.py` — 3 tests, all pass: extraction uses explicit model not active provider; defaults from config; manager wires settings.

## Fourth slice completed: Workstream 1 — direct conversational path for trivial turns
- `app/core/assistant.py` — added `_is_trivial_turn()`; greetings/short conversational turns (≤6 words, no memory instruction, not ambiguous/complex) skip background memory extraction (directive §2.6, §2.11). Memory instructions and substantive turns still extract. Planner already bypassed for short turns (verified by `tests/test_t071_routing.py`).
- `tests/test_trivial_turn_direct_path.py` — 3 tests, all pass: greeting uses direct path, no planner, no extraction; substantive memory instruction still extracts.

## Fifth slice completed: Production Voice Registry Wiring
- `app/voice/providers/factory.py` — added `build_default_stt_registry()` (Indic-Transcribe-Flex) and `build_default_tts_registry()` (Piper EN/HI, Pocket Hindi, Edge TTS gated on `HYBRID_TTS_ONLINE_ENABLED`).
- `app/voice/providers/registry.py` — added `close_all()` to `STTProviderRegistry`.
- `app/voice/tts.py` — `TextToSpeech.__init__` skips eager `PiperVoice.load` when `tts_registry` is supplied, derives `sample_rate` from the selected provider, wraps `synthesize_with_fallback` iteration in `NoProviderSelectedError` handling, and calls `tts_registry.close_all()` on `close()`.
- `app/voice_v2/engine.py` — `VoiceEngine` avoids creating a redundant `SpeechToTextEngine` when `stt_registry` is supplied, handles `dict` payloads and `NoProviderSelectedError` in `listen()`, and calls `stt_registry.close_all()` in `hibernate()`/`close()`.
- `app/main.py` — added `create_voice_subsystems()` and wired `build_default_tts_registry()` -> `TextToSpeech(tts_registry=...)` and `build_default_stt_registry()` -> `VoiceEngine(stt_registry=...)` in `main()`.
- `tests/test_voice_registry_wiring.py` — 5 integration tests, all pass (mocked hardware/audio): factory defaults, startup wiring without eager Piper load, and verification that disabling TTS/STT providers prevents their use.

## Sixth slice completed: Hybrid STT/TTS Policy Router
- `app/core/config.py` — added `VOICE_ROUTING_MODE` (`offline-only`, `local-preferred`, `cloud-allowed`; default `local-preferred`), `VOICE_ALLOW_CLOUD_FALLBACK` (default `False`), `VOICE_PREFERRED_STT_PROVIDER`, `VOICE_PREFERRED_TTS_PROVIDER`, `VOICE_STT_PRIORITY`, `VOICE_TTS_PRIORITY`, and `VOICE_PREFERRED_LANGUAGE`.
- `app/voice/providers/routing.py` — implemented shared `HybridVoiceRouter`, `VoiceRoutingPolicy`, `VoiceRoutingMode`, `RoutingDecision`, and `detect_tts_language()` without coupling STT and TTS adapters:
  - `offline-only`: excludes all cloud (`offline=False`) providers, including fallback.
  - `local-preferred`: ranks local providers ahead of cloud; uses cloud fallback only when `allow_cloud_fallback=True`.
  - `cloud-allowed`: permits cloud providers without making them mandatory; preference, priority, and language compatibility govern ordering, with local fallback on network/provider failure.
  - Skips disabled, unavailable, and unhealthy providers; matches EN/HI/mixed language capabilities (`mixed` TTS selects Hindi-capable local voice in local/offline modes or bilingual cloud voice when permitted).
- `app/voice/providers/registry.py` & `app/voice/providers/tts_registry.py` — integrated optional `HybridVoiceRouter` and per-turn `last_decision` (`RoutingDecision` exposing `provider`, `model`, `voice`, `language`, `mode`, `offline`, `fallback_used`).
- `app/voice/providers/factory.py`, `app/voice/tts.py`, `app/voice_v2/engine.py` — attached `HybridVoiceRouter(VoiceRoutingPolicy.from_settings())` in default factories; exposed `last_tts_decision` / `last_stt_decision` and per-turn structured logging.
- `tests/test_hybrid_voice_routing.py` — 13 tests covering all three routing modes, EN/HI/mixed language selection (TTS & STT), disabled/unhealthy providers, network fallback, `RoutingDecision` fields (`provider`, `model`, `voice`, `mode`, `reason`, `fallback_used`), and settings loading (all mocked, no live hardware/network).

## Seventh slice completed: Streaming TTS & Low-Latency Pipeline Audit
- **Audit findings**:
  - `app/main.py` connects `edith.respond_stream(...)` → `extract_speech_chunks(speech_buffer)` → `speech_queue` → `speech_worker` → `TextToSpeech.speak_stream()`, so the first complete sentence begins synthesis before the full LLM response finishes.
  - `PiperProvider` yields incremental audio chunks; `EdgeTTSProvider` buffers MP3 per sentence.
  - `TextToSpeech.speak_stream()` holds `_speech_lock` (preventing overlapping playback) and uses a bounded `audio_queue` (`AUDIO_QUEUE_SIZE = 4`) + FIFO `speech_queue`.
  - **Gap fixed**: `TextToSpeech` had no external `cancel()` / `cancel_event` mechanism to interrupt active synthesis and playback.
- `app/voice/tts.py` — added `TextToSpeech.cancel()` and optional `cancel_event` parameter on `speak_stream()`, draining `audio_queue` on exit so the producer thread never blocks.
- `tests/test_streaming_tts_pipeline.py` — 4 tests verifying first-sentence playback before response completion, strict FIFO chunk ordering, `cancel()` interruption, and no duplicate speech on mid-stream provider failure (mocked, no hardware).

## Eighth slice completed: Cancellation Lifecycle Audit
- **Root causes found & fixed in `app/voice/tts.py`**:
  1. `_produce_audio` exited on `stop_event.is_set()` without calling `speech_queue.task_done()` for remaining items, which could deadlock `speech_queue.join()` in `app/main.py`. Fixed by draining `speech_queue` with `task_done()` in `_produce_audio`'s `finally:` block when cancelled.
  2. `TextToSpeech.cancel()` did not abort audio already submitted to `output_stream`. Fixed by calling `output_stream.abort()` (when available) on `cancel()` and restarting an inactive `output_stream` at the start of the next `speak_stream()` turn.
  3. `TextToSpeech.close()` acquired `_speech_lock` before cancelling active speech, risking shutdown stalls. Fixed by calling `self.cancel()` before acquiring `_speech_lock`.
- **Cooperative vs. non-interruptible boundaries**:
  - Cooperative cancellation: `speak_stream()`, `_produce_audio()`, `audio_queue`, `speech_queue`, and `output_stream.abort()`.
  - Non-interruptible mid-call: synchronous `TTSProvider.synthesize(text)` calls (e.g., `EdgeTTSProvider` waiting on `asyncio.run(...)` or `PiperVoice` generating a single chunk) and `edith.respond_stream(...)` LLM token generation (no `cancel_event` parameter in `respond_stream`).
- `tests/test_cancellation_lifecycle.py` — 5 tests covering cancellation during LLM generation/pending queue, multi-chunk synthesis, fresh-turn recovery, provider failure + repeated `cancel()`, and `close()` during active speech (mocked, no hardware).

## Ninth slice completed: LLM Generation Cancellation
- `app/llm/client.py` — `OllamaClient.generate_stream()` accepts optional `cancel_event`, stops yielding tokens when set, and closes the underlying `_generate_stream` iterator in `finally:`.
- `app/core/assistant.py` — `VesperAssistant.respond_stream()` accepts optional `cancel_event`, propagates it to `llm.generate_stream()` (with legacy `TypeError` fallback), closes the stream on cancellation, sets `TaskStatus.CANCELLED`, and skips `conversation.add_assistant_message()` so incomplete responses are not persisted as completed assistant messages.
- `app/main.py` — creates `turn_cancel_event = threading.Event()` per voice turn, passes it to both `speech_worker(..., cancel_event=turn_cancel_event)` and `edith.respond_stream(..., cancel_event=turn_cancel_event)`, and stops enqueueing speech chunks when set.
- `tests/test_llm_generation_cancellation.py` — 4 tests covering local/online stream cancellation, waiting-for-next-token cancellation, stream cleanup, fresh-turn recovery, no persistence of cancelled partial output, and normal non-cancelled persistence (mocked).
- **Limitation**: `cancel_event` is cooperative between yielded tokens; an HTTP/Ollama call blocked waiting for the next network chunk cannot be aborted mid-socket-read without closing the underlying iterator.

## Tenth slice completed: Live STT Silence Bug Investigation & Fix
- **Symptom**: After wake-word detection, `VoiceEngine.listen()` reported `[STT] No speech recognized.` with `stt_ms` ~0.2–0.4 ms.
- **Root cause**: `IndicTranscribeProvider.is_available()` in `app/voice/providers/indic_adapter.py` called `self._engine.get_model()`, but `SpeechToTextEngine` exposes `self._engine.model_manager.get_model()`. The resulting `AttributeError` was caught and cached `self._available = False`, causing `HybridVoiceRouter` to skip `indic-transcribe-flex` and `stt_registry.transcribe()` to raise `NoProviderSelectedError` in ~0.3 ms.
- **Fix**: Updated `IndicTranscribeProvider.is_available()` to check `self._engine.model_manager.get_model()` (falling back to `self._engine.get_model()` for legacy mocks), and added stage-by-stage audio RMS/peak/clipping + speaker-gate decision logging in `app/voice_v2/engine.py`.
- **Live verification**: Ran live 2s microphone capture + `build_default_stt_registry().transcribe(audio)` outside sandbox: `available: True`, `mic rms: 0.00807`, `processing_seconds: 0.193s`, `audio_duration_seconds: 2.0s`, `routing.provider: indic-transcribe-flex`.
- **Regression test**: Added `test_is_available_uses_model_manager_get_model` in `tests/test_stt_provider_registry.py`.

- Focused voice & LLM cancellation suite: **64 passed** (mocked, no hardware/network).
- Phase 2 regression suite: **92 passed** — no regressions.

### Hybrid Voice Routing Configuration Keys & Defaults
- `VOICE_ROUTING_MODE` (default: `local-preferred`; valid: `offline-only`, `local-preferred`, `cloud-allowed`)
- `VOICE_ALLOW_CLOUD_FALLBACK` (default: `false`)
- `VOICE_PREFERRED_STT_PROVIDER` (default: `""`)
- `VOICE_PREFERRED_TTS_PROVIDER` (default: `""`)
- `VOICE_STT_PRIORITY` (default: `""`, comma-separated)
- `VOICE_TTS_PRIORITY` (default: `""`, comma-separated)
- `VOICE_PREFERRED_LANGUAGE` (default: `""`; e.g., `en`, `hi`, `mixed`)
- `EdgeTTSProvider` also enforces `VOICE_ROUTING_MODE=offline-only` at the provider boundary (`is_available()` returns `False` and `synthesize()` raises `RuntimeError`).

- 33 provider registry tests pass; 13 memory extraction tests pass; trivial-turn tests 3 pass; routing (14) + conversational memory instructions (9) + memory extractor (7) + diagnostics (9) pass — no regressions.
