# VESPER System Architecture — Complete Guide

**VESPER** is a local-first, voice-first Windows desktop AI assistant that can "do anything" on your system — search the internet, visit websites, read/write files, control apps, manage Gmail/Calendar/Tasks, run code, and learn from experience. All processing is local-first with optional cloud models.

**Version:** 1.0 (Phase 3 complete)  
**Date:** 2026-12-20  
**Location:** `d:\Edith\`

---

## 1. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 6 — INTERFACE (VESPER's own UI)                                   │
│  pywebview + React/Vite orb + pystray tray + voice + CLI                │
├─────────────────────────────────────────────────────────────────────────┤
│ LAYER 5 — AGENT ORCHESTRATION (Agents Hub)                              │
│  router.py → decides: direct-chat OR activate specialist agent          │
│  agents_hub/ → one file per agent                                       │
│    coding_agent, browser_agent, research_agent,                         │
│    system_agent, morning_digest_agent                                   │
│  AgentHub → agents talk to each other & delegate tasks                  │
├─────────────────────────────────────────────────────────────────────────┤
│ LAYER 4 — ACTION (Sandboxed Tool Execution)                             │
│  ToolOrchestrator → dispatches through PermissionManager                │
│  web_search, visit_url, research_topic → INTERNET                       │
│  sandbox_run_python, sandbox_run_shell → CODE EXECUTION                 │
│  gmail_*, calendar_*, tasks_* → GOOGLE SERVICES                         │
│  filesystem, desktop, browser, system → LOCAL CONTROL                   │
├─────────────────────────────────────────────────────────────────────────┤
│ LAYER 3 — COGNITION                                                     │
│  model_router.py → cloud endpoint → fallback cloud → local Ollama       │
│  planner.py → bounded step-by-step plans (≤12 steps)                    │
│  verifier.py → independent read-only verification                       │
│  execution_engine.py → plan + verify + replan                           │
├─────────────────────────────────────────────────────────────────────────┤
│ LAYER 2 — PERCEPTION                                                    │
│  Wake word (OpenWakeWord) → STT (Indic-Transcribe-Flex)                 │
│  TTS (Piper / edge-tts) → voice pipeline v2                             │
├─────────────────────────────────────────────────────────────────────────┤
│ LAYER 1 — LEARNING & TRUST                                              │
│  PermissionManager → confirmation gates, origin isolation               │
│  SQLite memory → structured, vector, episodic                           │
│  Experience traces → learning loop (Phase 4)                            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. How a User Request Flows Through VESPER

```
You say: "Research the latest Python 3.13 features and summarize them"
      │
      ▼
1. Wake word detected → STT transcribes your voice
      │
      ▼
2. router.py decides: "research" → activate ResearchAgent
      (greetings/short chat go direct to LLM — no agent overhead)
      │
      ▼
3. model_router.py picks model:
   Groq llama-3.3-70b → if unreachable → Gemini → if unreachable → local Ollama
      │
      ▼
4. planner.py creates bounded plan:
   s1: web_search("Python 3.13 features")        [read-only]
   s2: visit_url(top result URL)                 [read-only]
   s3: research_topic("Python 3.13 features")    [multi-page]
      │
      ▼
5. execution_engine.py runs each step, verifier.py checks each result
      │
      ▼
6. ToolOrchestrator → PermissionManager → web_search/visit_url tools
      │
      ▼
7. Internet fetched → text extracted → synthesized summary
      │
      ▼
8. TTS speaks the answer back to you
```

---

## 3. What VESPER Can Do (By Agent)

| Agent | Capabilities | Tools |
|-------|-------------|-------|
| **ResearchAgent** | Search web, visit sites, multi-page research, cite sources | `web_search`, `visit_url`, `research_topic`, `google_search`, `read_file` |
| **BrowserAgent** | Navigate websites, read pages, click/fill forms, scroll | `browser_navigate`, `browser_read_page_text`, `browser_interact`, `web_search` |
| **CodingAgent** | Write/edit/debug code, run sandboxed Python | `write_file`, `replace_text`, `sandbox_run_python`, `codeact_python`, `read_file` |
| **SystemAgent** | Control apps, files, windows, system settings | `open_application`, `list_folder`, `read_file`, `desktop_*`, `get_system_status` |
| **MorningDigestAgent** | Scheduled daily briefing from system + reminders | `get_system_status`, `search_files`, `read_file` (scheduled via Scheduler) |

**Internet capabilities (no browser setup needed):**
- `web_search("query")` — DuckDuckGo search, no API key
- `visit_url("https://...")` — fetch and extract readable text from any webpage
- `research_topic("topic")` — search + visit multiple pages → synthesized summary

**Google services (one-click OAuth):**
- `gmail_list_messages`, `gmail_read_message`, `gmail_send_message`
- `calendar_list_events`, `calendar_create_event`
- `tasks_list`, `tasks_create`

---

## 4. Where to Configure Everything

### 4.1 API Keys → `.env` (project root: `d:\Edith\.env`)

Edit `.env` and add your keys:

```env
# --- Google OAuth (for Gmail/Calendar/Tasks one-click) ---
GOOGLE_CLIENT_ID=your_google_client_id_from_console.cloud.google.com
GOOGLE_CLIENT_SECRET=your_google_client_secret

# --- Cloud models (optional — VESPER falls back to local Ollama) ---
GROQ_API_KEY=your_groq_key          # fast coding/reasoning
GEMINI_API_KEY=your_gemini_key      # search/reasoning fallback
ONLINE_API_KEY=your_openai_key      # any OpenAI-compatible endpoint
ONLINE_API_BASE_URL=https://api.yourprovider.com/v1
ONLINE_MODEL=your-model-name

# --- Local LLM (always works, no API key) ---
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=edith:latest
```

**Get Google credentials:** Go to [console.cloud.google.com](https://console.cloud.google.com) → APIs & Services → OAuth 2.0 Client ID → create one for "Desktop app" → copy Client ID and Client Secret into `.env`.

### 4.2 Per-Agent Model Routing → `app/agents/model_policy.py`

```python
DEFAULT_AGENT_MODEL_POLICIES = {
    "coding_agent": AgentModelPolicy(
        agent_id="coding_agent",
        primary=ModelEndpoint(provider="groq", model="llama-3.3-70b-versatile", coding=True, reasoning=True),
        fallbacks=[
            ModelEndpoint(provider="gemini", model="gemini-2.5-flash", coding=True, reasoning=True),
            ModelEndpoint(provider="ollama", model="edith:latest", coding=True, reasoning=True),
        ],
        allow_cloud=True,
    ),
    # ... browser_agent, research_agent, morning_digest_agent (cloud + local fallback)
    "system_agent": AgentModelPolicy(
        agent_id="system_agent",
        primary=ModelEndpoint(provider="ollama", model="edith:latest", reasoning=True),
        allow_cloud=False,   # system control stays local-only
    ),
}
```

**Fallback order:** primary cloud → fallback cloud → local Ollama. If all cloud is down, VESPER still works on your local model.

### 4.3 Skills Marketplace → `app/extensions/skills/`

Skills are declarative (no code). Import from:
- `agentskills.io` open standard (any GitHub repo)
- OpenClaw (~13,700 skills)
- Hermes Agent (~150 skills)
- Local `SKILL.md` files

```python
from app.extensions.skills import default_marketplace
m = default_marketplace()
m.list_registry_skills("openclaw")      # browse available skills
m.install_from_registry("openclaw", "skill-id")  # install one
m.enable("skill-id")                     # activate it
```

---

## 5. How to Add a New Agent (5 minutes, pluggable)

1. Create `app/agents/agents_hub/my_agent.py` subclassing `Agent`.
2. Define `manifest_for()` with `allowed_tools`, `model_policy`, `budgets`.
3. Register once in `app/main.py` via `register_all()` or `agent_hub.register()`.
4. Done — no other code changes.

Example structure:
```python
class MyAgent(Agent):
    @classmethod
    def manifest_for(cls, *, enabled=False) -> AgentManifest:
        return AgentManifest(
            id="my_agent",
            name="My Agent",
            version="1.0.0",
            description="Does my thing",
            system_instructions="You are...",
            model_policy=ModelPolicy(provider="ollama"),
            allowed_tools=("web_search", "visit_url"),
            enabled=enabled,
        )
```

---

## 6. Safety Guardrails (Cannot Be Bypassed)

| Guardrail | What it does |
|-----------|-------------|
| **Confirmation gates** | Write/delete/close/shutdown require `confirm <id>` from you |
| **Origin isolation** | `local_interactive` vs `background` vs `remote` — separate permissions |
| **Sandboxed code** | CodeAct runs in isolated scratch dir, bounded time/output, no network |
| **Cloud fallback** | Unreachable cloud → local Ollama, never crashes |
| **No secret logging** | Tokens/prompts/outputs never written to traces |
| **Fail-closed** | Unknown/blocked tool → denied, not silently skipped |

---

## 7. Current Limitations (Known Flaws)

| Area | Limitation | Workaround |
|------|-----------|------------|
| **OAuth setup** | You must manually add `GOOGLE_CLIENT_ID`/`SECRET` to `.env` and complete the browser authorization flow once | One-time setup per Google account |
| **Cloud models** | Require internet + valid API keys; free tiers have rate limits | Falls back to local Ollama automatically |
| **Web research** | DuckDuckGo HTML scraping (no API) — may be rate-limited on heavy use | Add your own search API key in `web_research.py` |
| **Browser automation** | `browser_*` tools need a Playwright CDP endpoint (Chrome with remote debugging) | `web_search`/`visit_url` work without any browser |
| **Voice** | Wake word + STT need microphone hardware | Text CLI works without voice hardware |

---

## 8. Quick Start

```powershell
# 1. Add your keys to .env (Google Client ID/Secret, Groq/Gemini optional)
# 2. Start VESPER
.\Start_EDITH.bat

# 3. Say: "Hey VESPER, research the latest AI news and summarize it"
#    → ResearchAgent activates → web_search → visit_url → research_topic → speaks answer

# 4. Say: "Hey VESPER, send an email to alice@example.com saying hello"
#    → Gmail connector → OAuth (first time only) → gmail_send_message → confirm → sent

# 5. Say: "Hey VESPER, write a Python script to calculate fibonacci and run it"
#    → CodingAgent → write_file → sandbox_run_python → shows result
```

---

## 9. File Locations

| What | Path |
|------|------|
| Main entry | `d:\Edith\app\main.py` |
| Agent hub | `d:\Edith\app\agents\agents_hub\` |
| Agent base | `d:\Edith\app\agents\agent.py` |
| Smart router | `d:\Edith\app\agents\router.py` |
| Model policy | `d:\Edith\app\agents\model_policy.py` |
| Model router | `d:\Edith\app\agents\model_router.py` |
| Web research | `d:\Edith\app\tools\web_research.py` |
| OAuth2 | `d:\Edith\app\integrations\oauth2.py` |
| Google connectors | `d:\Edith\app\integrations\google_connectors.py` |
| Skills marketplace | `d:\Edith\app\extensions\skills\marketplace.py` |
| Tool registry | `d:\Edith\app\tools\registry.py` |
| Permissions | `d:\Edith\app\tools\permissions.py` |
| Config (env vars) | `d:\Edith\app\core\config.py` |
| API keys | `d:\Edith\.env` |
| Master plan | `d:\Edith\docs\plans\VESPER_Do_Anything_Master_Plan.md` |

---

**Bottom line:** VESPER now searches the internet, visits websites, manages Gmail/Calendar/Tasks, runs code safely, controls your desktop, and learns — all through one modular, pluggable system where every agent, skill, and MCP server is visible and easy to add.
