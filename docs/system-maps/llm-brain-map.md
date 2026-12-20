# LLM ("Brain") System — End-to-End Map, File Connections & Debug Guide

## 1. End-to-End LLM & Brain Flow (Start to Finish)

```mermaid
flowchart TD
    USER[User Speech / Text] --> ASST[app/core/assistant.py<br/>EdithAssistant.respond_stream]
    ASST --> ENV[app/environment/context.py<br/>+ request_understanding.py]
    ASST --> MEM[app/memory/service.py<br/>Memory Retrieval]
    ASST --> PERS[app/core/personality/manager.py<br/>Personality & Humour]

    ASST --> CLIENT[app/llm/client.py<br/>OllamaClient - Unified LLM Facade]
    CLIENT --> MM[app/llm/model_manager.py<br/>ModelManager]

    subgraph "Dynamic Model Inventory & State"
        MM --> JSON[models/llm/models.json + .env]
        MM --> RS[app/core/runtime_state.py<br/>Authoritative Active Model State]
        MM --> CAT[app/llm/model_catalog.py<br/>ModelCatalog Capabilities]
        MM --> PM[app/llm/provider_manager.py<br/>ProviderConfig & Credentials]
        MM --> REC[app/llm/provider_recovery.py<br/>Health & Recovery]
    end

    CLIENT -->|provider == ollama| OLL[Local Ollama API /api/chat]
    CLIENT -->|provider == groq / openai-compatible| ONL[llm/online_client.py<br/>OnlineLLMClient]
    CLIENT -->|provider == gemini| GEM[llm/online_client.py<br/>Gemini Native API]

    subgraph "Native Multi-Step Tool Loop (MAX_TOOL_ROUNDS = 12)"
        OLL <-->|tool_calls / observations| ORCH[app/tools/orchestrator.py<br/>ToolOrchestrator]
        ONL <-->|tool_calls / observations| ORCH
        GEM <-->|tool_calls / observations| ORCH
    end

    CLIENT --> FO[app/llm/failover_orchestrator.py<br/>Explicit Failover / No Silent Switch]
```

---

## 2. File-to-File Connections

| Layer | File | Connects To | Role |
|---|---|---|---|
| **Assistant Brain** | [app/core/assistant.py](file:///d:/Edith/app/core/assistant.py) | `OllamaClient`, `MemoryService`, `PersonalityManager`, `EnvironmentContext`, `RequestUnderstandingService`, `ExecutionEngine` | Builds context/prompt, routes long conversational turns directly to LLM (only explicit planning/multi-step action requests set `is_complex=True`), streams output, records experience traces |
| **Request Understanding & Planning** | [request_understanding.py](file:///d:/Edith/app/environment/request_understanding.py), [planner.py](file:///d:/Edith/app/agents/planner.py), [execution_engine.py](file:///d:/Edith/app/agents/execution_engine.py), [agent.py](file:///d:/Edith/app/agents/agent.py) | `ToolOrchestrator`, `Verifier`, `PlanningService`, `AgentHub` | Strict `is_complex` gating; `Planner` uses `limit=24` schemas, markdown-fence JSON extraction, and 1 validation self-correction retry; `CodingAgent` + `AgentHub` handle specialist delegation & agent-to-agent messaging |
| **Unified LLM Client** | [app/llm/client.py](file:///d:/Edith/app/llm/client.py) | `ModelManager`, `OnlineLLMClient`, `ToolRegistry`, `ToolOrchestrator`, `structured_fallback.py` | Routes to active local/cloud provider, runs multi-round native tool loop (`MAX_TOOL_ROUNDS = 12`), reports inference health |
| **Online Client** | [llm/online_client.py](file:///d:/Edith/llm/online_client.py) | `ONLINE_API_*`, `GEMINI_API_KEY`, `ToolOrchestrator` | Executes OpenAI-compatible (Groq, etc.) and Gemini native API requests + tool-calling loops |
| **Model Manager** | [app/llm/model_manager.py](file:///d:/Edith/app/llm/model_manager.py) | `models/llm/*.json`, `.env`, `RuntimeStateManager`, `ModelCatalog`, `ProviderManager` | Discovers configured models, probes availability dynamically by `runtime`, validates & switches active model |
| **Model Catalog** | [app/llm/model_catalog.py](file:///d:/Edith/app/llm/model_catalog.py) | `ModelManager` | Stores advertised vs verified capabilities (`reasoning`, `coding`, `tool_calling`, `vision`) |
| **Provider Manager & Recovery** | [provider_manager.py](file:///d:/Edith/app/llm/provider_manager.py), [provider_recovery.py](file:///d:/Edith/app/llm/provider_recovery.py), [failover_orchestrator.py](file:///d:/Edith/app/llm/failover_orchestrator.py) | `ModelManager`, `OllamaClient` | Holds provider enablement/URLs/credentials in memory and tracks provider health |
| **Model Tools** | [app/tools/model_tools.py](file:///d:/Edith/app/tools/model_tools.py) | `ModelManager`, `app/tools/registry.py` | Exposes `get_active_model`, `list_available_models`, `switch_model` to the LLM |

---

## 3. Where to Add or Switch Models

| What You Want to Change | File to Edit |
|---|---|
| Add new local or cloud LLM models | [models/llm/models.json](file:///d:/Edith/models/llm/models.json) (reference `.env` key names, never put raw keys in JSON) |
| Set API keys, base URLs, default models, timeouts | [.env](file:///d:/Edith/.env) (`OLLAMA_MODEL`, `ONLINE_API_BASE_URL`, `ONLINE_API_KEY`, `ONLINE_MODEL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `HYBRID_ONLINE_ENABLED`) |
| Ask VESPER live to inspect or switch | Say `"which model are you using?"`, `"list available models"`, or `"switch model to <name>"` |

---

## 4. Manual Debug Checklist

1. **Active model shows `none` or wrong provider**:
   - Check `ONLINE_API_BASE_URL` in `.env` starts with `https://` (e.g., `https://api.groq.com/openai/v1`), not an API key.
   - Check Ollama is running (`http://localhost:11434/api/tags`) if expecting `edith:latest`.
   - Run quick check:
     ```powershell
     .\.venv\Scripts\python.exe -c "from app.llm.model_manager import get_manager; m=get_manager(); print(m.describe_active()); print(m.describe_available())"
     ```
2. **Cloud model not appearing in `list_available_models`**:
   - Ensure the model is in [models/llm/models.json](file:///d:/Edith/models/llm/models.json) with `"enabled": true` and its `api_key_env` / `base_url_env` variables are populated in `.env`.
3. **Run automated LLM & model tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_model_catalog.py tests/test_model_registry.py tests/test_model_state_authoritative.py tests/test_t071_routing.py tests/test_t072_unified_llm_interface.py -q
   ```
