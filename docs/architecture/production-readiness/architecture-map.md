# VESPER Architecture Map

Current runtime architecture as verified during Phase 0 baseline audit.

## Subsystems

| Subsystem | Key Files | Responsibility |
|-----------|-----------|----------------|
| Entry point | `app/main.py` | App lifecycle, TTS worker, run_assistant loop, webview GUI |
| Assistant | `app/core/assistant.py` | `VesperAssistant.respond_stream()` — conversation routing, memory, experience recording |
| Orchestration controller | `app/core/orchestration_controller.py` | Task lifecycle, status transitions, task events |
| Runtime state | `app/core/runtime_state.py` | `RuntimeStateManager` — authoritative active model/provider state, health |
| LLM client | `app/llm/client.py` | `OllamaClient` — Ollama + online provider routing, fast_route |
| Model manager | `app/llm/model_manager.py` | Config-driven inventory, switching, probes, no silent fallback |
| Model catalog | `app/llm/model_catalog.py` | Advertised/verified capability registry |
| Online client | `app/llm/online_client.py` | `OnlineLLMClient` — Groq/Gemini |
| Conversation | `app/conversation/service.py` | `ConversationService` — message storage, background worker |
| Memory | `app/memory/` | Extractor, manager, structured store, workers |
| Tools registry | `app/tools/registry.py` | Tool registration with permissions/risk |
| Tools orchestrator | `app/tools/orchestrator.py` | Authorization, dispatch, execution, confirmation |
| Tool permissions | `app/tools/permissions.py` | Risk tiers, confirm/allow/deny policy |
| Tool base | `app/tools/base.py` | `ToolRegistry`, `ToolSpec` |
| Request understanding | `app/environment/request_understanding.py` | `RequestUnderstandingService` — conservative interpretation |
| Proactive | `app/proactive/service.py` | Evidence-based suggestions, consented tool actions |
| Extensions | `app/extensions/registry/` | Extension manager, capability engine, evolution, skill builder |
| Database | `app/memory/database.py` | `SCHEMA_VERSION = 16`, schema initialization/migrations |
| Voice | `app/voice/`, `app/voice_v2/` | STT, VAD, TTS, wake word, audio pipeline |

## Data Flow — Conversation Turn

1. Voice captures utterance → STT transcribes
2. `VesperAssistant.respond_stream()`:
   a. Handles confirmation/resume
   b. Retrieves memory context
   c. `RequestUnderstandingService.understand()` parses intent
   d. `OrchestrationController.start_task()` creates task
   e. Routes: memory instruction → store; complex → ExecutionEngine; else → LLM `generate_stream()`
   f. Streams LLM response, chunks for TTS, queues to TTS worker
   g. `finally`: records experience trace via `ConversationService.record_experience()`
3. TTS worker synthesizes and plays chunks in order
4. Loop back to listening

## Data Flow — Model Switch

1. User says "switch to <model>"
2. `OllamaClient.generate_stream()` intercepts model-management query
3. Calls `ModelManager.switch(request)`:
   a. `resolve()` → `ModelDescriptor`
   b. `is_available(target, fresh=True)` probe
   c. `state.set_active(target)` (atomic promotion, previous preserved)
4. No automatic fallback; failure reports and waits for user decision

## Protected Core

Per master directive §2.3: identity/personality, memory, voice orchestration,
LLM orchestration, security/permissions, runtime, execution engine, Extension
Manager. VESPER must not autonomously rewrite, patch, or grant permissions to
its own protected Core.

## Key Design Constraints

- No automatic provider fallback (by design; user must explicitly switch)
- Local-first / offline policy supported
- Secret references via environment variables, never in config files/logs
- Task outcome taxonomy: succeeded, failed, partially_completed,
  awaiting_clarification, awaiting_authorization, cancelled, timed_out
- One authoritative `runtime_state` singleton; `ModelManager` owns it
