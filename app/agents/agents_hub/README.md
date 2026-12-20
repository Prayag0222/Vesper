# VESPER Agents Hub

This folder contains **one file per specialist agent**, plus the shared
infrastructure that connects them together. Each agent is self-contained,
pluggable, and runs through the same safety pipeline — no agent can bypass
`PermissionManager` or register its own tools.

## Folder Layout

```
app/agents/
├── agent.py              # Base Agent, AgentManifest, AgentResult, AgentHub
├── router.py             # Smart activation: direct-chat vs agent routing
├── model_policy.py       # Per-agent model preferences (cloud + local)
├── model_router.py       # Probes cloud availability, falls back to local
├── planner.py            # Planner (bounded step-by-step planning)
├── verifier.py           # Verifier (independent read-only verification)
├── execution_engine.py   # ExecutionEngine (plan + verify + replan)
├── plan_contracts.py     # Data contracts for plans and steps
└── agents_hub/           # ← one file per specialist agent
    ├── __init__.py       # Exports + register_all()
    ├── coding_agent.py   # Code writing, editing, sandboxed execution
    ├── browser_agent.py  # Web navigation, reading, extraction
    ├── research_agent.py # Multi-source research with citations
    ├── system_agent.py   # Desktop, filesystem, system control
    └── morning_digest_agent.py  # Scheduled briefing agent
```

## How All Agents Work Together

```
User utterance
      │
      ▼
app/agents/router.py  ◄── Smart activation
      │  (direct chat vs agent)
      │
      ├─ direct_chat ────────► LLM responds directly (no planner, no tools)
      │
      └─ agent ───────────────► Specialist agent (from agents_hub/)
            │
            ▪ CodingAgent      → codeact_python, sandbox_run_python, file tools
            ▪ BrowserAgent     → browser_navigate, browser_read_page_text, etc.
            ▪ ResearchAgent    → google_search, search_files, read_file
            ▪ SystemAgent      → get_system_status, desktop_* tools
            ▪ MorningDigestAgent → scheduled briefing (read-only tools)
            │
            ▼
    app/agents/model_router.py  ◄── Picks model endpoint
            │  (cloud endpoint → fallback cloud → local Ollama)
            │
            ▼
    app/agents/planner.py       ◄── Bounded plan (≤12 steps, ≤2 replans)
            │
            ▼
    app/agents/execution_engine.py ◄── Execute + verify each step
            │
            ▼
    app/tools/orchestrator.py   ◄── Tool dispatch (ToolOrchestrator)
            │
            ▼
    app/tools/permissions.py    ◄── Permission gates (confirmation, origin)
            │
            ▼
    app/tools/*.py              ◄── Actual handlers (filesystem, browser, etc.)
```

### Activation Rules (router.py)

| User input | Route | What happens |
|------------|-------|--------------|
| "hello", "hi", "how are you", short chit-chat | **direct_chat** | LLM responds directly. No planner, no tools, no agent overhead. |
| "open Chrome", "create file", "search X", "write code" | **agent** | Best-fit specialist agent activates, plans, executes with verification. |
| "what is…", "tell me about…", "search…" | **agent** → ResearchAgent | Research agent gathers sources and returns findings. |
| "every morning…", "morning digest" | **agent** → MorningDigestAgent | Scheduled briefing agent runs through the Scheduler. |

The router prevents the planner from firing on trivial conversational turns,
which was the "planner gets stuck on unnecessary detail" problem you mentioned.

## Where to Change Model Settings & APIs

### 1. API Keys → go in `.env` (project root)

Edit `d:\Edith\.env` and add your cloud provider keys:

```env
# Groq (fast coding/reasoning model)
GROQ_API_KEY=your_groq_key_here

# Gemini (search/reasoning)
GEMINI_API_KEY=your_gemini_key_here

# OpenAI-compatible (any OpenAI-compatible endpoint)
ONLINE_API_KEY=your_online_key_here
ONLINE_API_BASE_URL=https://api.yourprovider.com/v1
ONLINE_MODEL=your-model-name
```

### 2. Cloud on/off per agent → `app/agents/model_policy.py`

Each agent has `allow_cloud=True/False` in `DEFAULT_AGENT_MODEL_POLICIES`:

```python
"coding_agent": AgentModelPolicy(
    agent_id="coding_agent",
    primary=ModelEndpoint(provider="groq", model="llama-3.3-70b-versatile", coding=True, reasoning=True),
    fallbacks=[
        ModelEndpoint(provider="gemini", model="gemini-2.5-flash", coding=True, reasoning=True),
        ModelEndpoint(provider="ollama", model="edith:latest", coding=True, reasoning=True),
    ],
    allow_cloud=True,          # set False to force local-only for this agent
    probe_timeout_seconds=5.0,
),
```

| Agent | Primary cloud model | Fallbacks | Local fallback |
|-------|-------------------|-----------|----------------|
| `coding_agent` | Groq `llama-3.3-70b-versatile` | Gemini `gemini-2.5-flash` → Ollama | Ollama `edith:latest` |
| `browser_agent` | Groq `llama-3.1-8b-instant` | Gemini `gemini-1.5-flash` → Ollama | Ollama `edith:latest` |
| `research_agent` | Groq `llama-3.3-70b-versatile` | Gemini `gemini-2.5-flash` → Ollama | Ollama `edith:latest` |
| `system_agent` | (none — local only) | — | Ollama `edith:latest` |
| `morning_digest_agent` | Groq `llama-3.1-8b-instant` | Gemini `gemini-1.5-flash` → Ollama | Ollama `edith:latest` |

### 3. Which cloud models to use where

- **Coding agent**: Use a strong reasoning code model (Groq `llama-3.3-70b`, Gemini `gemini-2.5-flash`).
- **Browser/Research agent**: Use fast models with search capability (Groq `llama-3.1-8b-instant`, Gemini `gemini-1.5-flash`).
- **System agent**: Local-only by default (file/system control shouldn't need cloud).
- **Morning Digest**: Fast model is fine (Groq `llama-3.1-8b-instant`).

### 4. Fallback behavior

If cloud is unavailable or `allow_cloud=False`:
1. Router probes each cloud endpoint (bounded timeout, default 4-6s).
2. If none respond, falls back to **local Ollama** (`edith:latest`).
3. Results are cached for 60s so you don't probe dead endpoints every turn.

## How to Add a New Agent

1. Create `app/agents/agents_hub/<name>_agent.py` subclassing `Agent`.
2. Define `manifest_for()` with `allowed_tools`, `model_policy`, `budgets`.
3. Optionally override `route_model()` if you want custom model routing.
4. Register it once in `app/main.py` via `register_all()` or `agent_hub.register()`.
5. No other code needs to change.

## How to Add a New Skill / MCP Server

Skills and MCP servers are **declarative** — you don't edit agent code:

- **MCP servers**: Add to `VESPER_MCP_SERVERS_CONFIG` (JSON) or register via
  `mcp_register_stdio_server` / `mcp_register_http_server` tools. They appear
  as `mcp.<server>.<tool>` in the tool registry and agents can use them if
  listed in `allowed_tools`.
- **Skills**: Imported through the skill builder (`SKILL.md` files) via the
  `import_skill` tool.

## API Key Priority

1. **Cloud models**: `GROQ_API_KEY`, `GEMINI_API_KEY`, `ONLINE_API_KEY` (from `.env`)
2. **Local LLM**: Ollama running at `OLLAMA_BASE_URL` (default `http://localhost:11434`), model `OLLAMA_MODEL` (default `edith:latest`)
3. **Voice**: `VOICE_ROUTING_MODE` (`offline-only` / `local-preferred` / `cloud-allowed`) in `app/core/config.py`

## Safety Guardrails (cannot be bypassed by agents)

- Every destructive action (write, delete, close app, shutdown) requires `confirm <id>` from you.
- Agents run through `ToolOrchestrator → PermissionManager` — origin isolation (`local_interactive` vs `background` vs `remote`).
- Cloud endpoints are probed before use; unreachable clouds fall back to local Ollama.
- No agent registers tools or grants itself permissions.
