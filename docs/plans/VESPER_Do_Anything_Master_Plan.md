# VESPER → "Do Anything" Local Desktop AI: Master Implementation Plan

**Project:** VESPER (local-first Windows desktop voice assistant)  
**Goal:** Make VESPER capable of doing anything on the user's system — open Chrome, create/delete files, write and execute code, control applications, automate workflows, learn from experience — running primarily offline, modular, safe, and extensible.  
**Inspiration pattern:** OpenJarvis-style modular agent architecture (orchestrator → tool registry → sandbox → skills → learning loop)  
**UI note:** VESPER keeps its own UI (pywebview + React/Vite + pystray). We do **not** copy OpenJarvis UI/Tauri; we build VESPER's own interface later.  
**Stack constraint:** Free / open-source / self-hostable parts only. No paid SaaS dependencies.

**Status date:** 2026-12-20  
**Current branch:** `dev`  
**Progress:** Phase 0 complete ✅ | Phase 1 complete ✅ | Phase 2 complete ✅ | Phase 3 complete ✅ | Phase 4 complete ✅ | Phase 5 complete ✅ | Phase 6 complete ✅  
**Phase 6 built:** Continuous Operative Agent (`app/agents/operative.py` — watches Documents/Desktop, proposes read/inspect actions via PROACTIVE_SUGGESTION, user confirms via confirm/reject), Provider Health Monitor (`app/llm/provider_health.py` — observe-only by default, bounded retries ≤2, fail-closed, reports unhealthy providers), both wired into `main.py` startup (operative watches home Documents/Desktop, health monitor auto_failover opt-in via preset/VESPER_AUTO_FAILOVER).

---

## 0. Executive Summary

VESPER already has the hardest half built: a production voice pipeline (v2 STT/TTS with hybrid routing), OpenWakeWord wake-word detection, Ollama LLM routing, SQLite memory, a formal PermissionManager with origin isolation, a production-readiness defect program, and a knowledge/user/planning engine.

What is missing to "do anything on the system like OpenJarvis":

| Capability | VESPER Today | Target State |
|---|---|---|
| Open/control any app (Chrome, etc.) | `open_application` (basic, Chrome-only alias) | Universal app discovery + control + window focus |
| Create/delete/edit any file | `write_file`/`create_file`/`delete_file` (partial, blocked) | Full filesystem agent with sandbox + confirmation |
| Write & execute code | None (no sandbox/CodeAct) | CodeAct agent in isolated sandbox |
| Browser automation (navigate, read, click) | Playwright bridge (disabled) | Live browser control with grounded verification |
| Autonomous / scheduled agents | Proactive reminders only | Persistent operative + scheduler + morning digest |
| Skill marketplace import | ExtensionManager (manifest, no marketplace) | Installable/syncable skills (agentskills.io/OpenClaw/Hermes) |
| MCP client connections | `mcp_bridge.py` disabled/fail-closed | Enabled MCP client to 1000+ servers |
| Trace-based learning loop | ExperienceStore + LearningEngine (basic) | Trace→outcome→model-improvement loop + eval leaderboard |
| Packaged installer + auto-update | `Start_EDITH.bat` / `.vbs` | Proper installer + auto-updater |

This plan builds those capabilities in **6 phases** over ~20 weeks, each phase ending in a verifiable milestone.

---

## 1. Target Architecture (Modular Blueprint)

Six layers, each replaceable and testable in isolation:

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 6 — Interface (VESPER's own UI)                       │
│  pywebview + React/Vite orb + pystray tray + CLI            │
├─────────────────────────────────────────────────────────────┤
│ Layer 5 — Orchestration & Agent Modes                       │
│  simple / orchestrator / native_react / codeact / operative │
│  / scheduler / morning_digest / monitor                     │
├─────────────────────────────────────────────────────────────┤
│ Layer 4 — Action (Sandboxed)                                │
│  ToolOrchestrator + MCP client + filesystem + shell +       │
│  browser + desktop UIA + system + code sandbox              │
├─────────────────────────────────────────────────────────────┤
│ Layer 3 — Cognition                                           │
│  LLM routing (Ollama + cloud) + planner + request           │
│  understanding + memory + user model + knowledge engine     │
├─────────────────────────────────────────────────────────────┤
│ Layer 2 — Perception                                          │
│  Wake-word + STT + TTS (v2 voice) + screen/OCR + filesystem │
│  watcher + system monitor + window enumeration              │
├─────────────────────────────────────────────────────────────┤
│ Layer 1 — Learning & Trust                                    │
│  Trace storage + outcome eval + eval leaderboard +          │
│  PermissionManager (origin isolation, confirmation gates)   │
└─────────────────────────────────────────────────────────────┘
```

**Design rules:**
- Local-first: Ollama for LLM, Piper/Indic for voice, SQLite for memory. Cloud only as opt-in fallback.
- Safety-first: Every destructive/consequential action requires confirmation (one-shot, bound to exact args). Sandbox for code execution.
- Modular: Providers (STT/TTS/LLM), tools, skills, and MCP servers are pluggable via registry — no hardcoding in Core.
- Voice-native: Wake-word → STT → LLM → TTS is the default path; GUI and CLI are secondary interfaces.

---

## 2. Phase 0 — Foundation, Audit & Safety Hardening (Weeks 1–2)

**Objective:** Lock down the existing codebase, enable the disabled MCP bridge, add a code sandbox, and fix all open defects so we have a stable base to build on.

### 2.1 Objectives
- Resolve all open production-readiness defects (D-01…D-10).
- Enable and harden `app/tools/mcp_bridge.py` (MCP client) with trusted risk classification + central `ToolOrchestrator` dispatch.
- Add an isolated code sandbox for generated Python/shell execution.
- Add a unified "system action" tool surface (app control, window focus, file watcher).
- Establish CI test gate: full regression suite must pass before any phase is considered complete.

### 2.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 0.1 | Fix D-10 (live voice test) or document hardware requirement | `tests/test_voices.py` | — |
| 0.2 | Enable MCP bridge: register MCP tools through `ToolRegistry` with `normal`/`confirm`/`blocked` risk | `app/tools/mcp_bridge.py`, `app/tools/registry.py` | MCP (Model Context Protocol) |
| 0.3 | Add MCP client connector to list/call tools from remote MCP servers | `app/tools/mcp_client.py` (new) | MCP SDK (community) |
| 0.4 | Add code sandbox: run generated Python/shell in isolated subprocess/container | `app/tools/sandbox.py` (new) | `subprocess`, `tempfile`, `Docker` (optional self-hosted) |
| 0.5 | Add universal app discovery (enumerate installed apps, windows, processes) | `app/tools/app_discovery.py` (extend), `app/environment/discovery.py` | `psutil`, Win32 APIs, `Get-StartApps` |
| 0.6 | Add filesystem watcher (detect changes for reactive agents) | `app/memory/workers/filesystem_watcher.py` (new) | `watchdog` |
| 0.7 | Full regression suite passes (567+ tests, 0 failed) | `tests/` | pytest |

### 2.3 Exit Criteria (Phase 0 Complete)
- [ ] All D-01…D-10 defects fixed or documented with reason.
- [ ] `mcp_bridge` enabled and can connect to at least one public MCP server (e.g., filesystem MCP server).
- [ ] Sandbox can run `print("hello")` and return output without touching host filesystem outside temp dir.
- [ ] `pytest` full suite: 0 failed, 0 error.

---

## 3. Phase 1 — System Action Layer (Weeks 3–5)

**Objective:** Give VESPER the ability to open/control any application, manage files, control the browser, and send system commands safely — the "do anything on my system" core.

### 3.1 Objectives
- Open any installed application by name (not just Chrome aliases).
- Focus, minimize, restore, close any window by title/AutomationId.
- Create, read, update, delete files and folders anywhere in user-approved roots.
- Browser automation: open URL, navigate, read visible text, click element, download file (with confirmation).
- System control: volume, brightness, power, processes, clipboard.
- Every destructive action (delete, write-over, close app, shutdown) requires one-shot confirmation.

### 3.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 1.1 | Universal `open_application(app_name)` — search PATH + installed apps registry + common install dirs | `app/tools/system_tools.py`, `app/tools/app_discovery.py` | `psutil`, Win32, registry |
| 1.2 | Window control: focus/minimize/restore/close by title or AutomationId (UIA) | `app/tools/windows_uia.py`, `app/tools/desktop_interaction.py` | `pygetwindow`, `comtypes`/`pywinauto`, UIA |
| 1.3 | File agent: full CRUD with approval roots, confirmation for overwrite/delete | `app/tools/file_tools.py`, `app/tools/filesystem/` | `pathlib`, `shutil` |
| 1.4 | Browser control: open URL, navigate, read page text, click/fill/download | `app/tools/browser_automation.py`, `app/tools/browser_session.py` | Playwright (existing bridge) |
| 1.5 | System tools: volume, brightness, processes, power, clipboard | `app/tools/system_tools.py`, `app/tools/media_tools.py` | `pycaw`, `screen_brightness_control`, `ctypes` |
| 1.6 | Confirmation gate: all `confirm`-risk tools queue one-shot confirmation bound to exact args | `app/tools/permissions.py`, `app/tools/orchestrator.py` | — (existing) |
| 1.7 | Integration tests: open Chrome, create file, read webpage, close app (mocked + live) | `tests/test_system_actions.py` (new) | pytest |

### 3.3 Exit Criteria (Phase 1 Complete)
- [ ] Voice command "open Chrome" → Chrome launches and focuses.
- [ ] Voice command "create file C:\Users\...\test.txt with hello" → file created, content verified.
- [ ] Voice command "read https://example.com" → page text returned and spoken.
- [ ] Delete file → confirmation prompted; without confirmation, action blocked.
- [ ] All Phase 1 tests pass.

---

## 4. Phase 2 — Autonomous Agent Core (Weeks 6–8)

**Objective:** Give VESPER the ability to reason, plan, and execute multi-step tasks autonomously (with user approval gates), like OpenJarvis's `orchestrator`, `native_react`, `native_openhands`, and `operative` agents.

### 4.1 Objectives
- Multi-turn agent loop: understand → plan → act → observe → verify → repeat (ReAct).
- CodeAct agent: write Python to solve a task, run in sandbox, iterate on error.
- Planner: bounded ExecutionPlan with dependencies, verification steps, max 12 steps, max 2 replans.
- Scheduler/daemon: persistent background agent (`operative`) + scheduled tasks (`morning_digest`, cron-like).
- Task state persisted in SQLite; resumable after interruption.

### 4.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 2.1 | ReAct agent loop: think → tool → observe → final answer | `app/agents/react_agent.py` (new) | Ollama function calling |
| 2.2 | CodeAct agent: generate Python, run in sandbox, capture output, self-correct | `app/agents/codeact_agent.py` (new), `app/tools/sandbox.py` | — |
| 2.3 | Planner with verification: each side-effecting step needs read-only verification call + assertion | `app/planning/service.py`, `app/agents/execution_engine.py`, `app/agents/verifier.py` | — (existing, extend) |
| 2.4 | Task lifecycle: RECEIVED→RUNNING→COMPLETED/FAILED with event bus | `app/core/orchestration_controller.py`, `app/core/lifecycle_models.py` | — (existing) |
| 2.5 | Persistent operative agent: long-running state, resumable tasks | `app/agents/operative.py` (new) | SQLite |
| 2.6 | Scheduler: cron-like + one-time scheduled tasks | `app/proactive/scheduler.py` (new) | `apscheduler` or `schedule` |
| 2.7 | Morning digest agent: email/calendar/news summary + TTS | `app/agents/morning_digest.py` (new) | `icalendar`, `feedparser` |
| 2.8 | Confirmation/resume flow for paused plans | `app/tools/permissions.py`, `app/core/assistant.py` | — (existing) |

### 4.3 Exit Criteria (Phase 2 Complete)
- [ ] Complex task "research topic X and write a summary file" completes via ReAct loop.
- [ ] CodeAct writes a Python script, runs it in sandbox, fixes error, returns result.
- [ ] Scheduled task runs at configured time and records outcome.
- [ ] Plan can be interrupted and resumed.

---

## 5. Phase 3 — Skills, Integrations & MCP (Weeks 9–11)

**Objective:** Make VESPER extensible like OpenJarvis — import skills from public registries, connect to OAuth services, and speak MCP to hundreds of servers.

### 5.1 Objectives
- Skill importer: install/sync/list skills from agentskills.io, OpenClaw (~13.7k), Hermes (~150).
- Skill lifecycle: install → enable → execute → benchmark → uninstall.
- OAuth connectors: Gmail, Calendar, Tasks (read + act with confirmation).
- MCP client: connect to stdio/HTTP MCP servers, expose their tools through VESPER's ToolOrchestrator.
- ExtensionManager upgraded to host skill activation with fail-closed host approval.

### 5.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 5.1 | Skill registry + importer (agentskills.io standard) | `app/extensions/skills/` (extend), `app/extensions/registry/manager.py` | agentskills.io, git |
| 5.2 | Import skills from OpenClaw (~13.7k) and Hermes (~150) registries | `app/extensions/skills/importers/` (new) | OpenClaw, Hermes Agent |
| 5.3 | Skill sandboxing: skills declare permissions, run with scoped grants | `app/extensions/manager.py`, `app/tools/permissions.py` | — |
| 5.4 | OAuth connector framework (Gmail/Calendar/Tasks) | `app/integrations/connector.py`, `app/integrations/manager.py` | `google-auth`, `requests-oauthlib` |
| 5.5 | MCP stdio + HTTP client: list tools, call tools, map to VESPER ToolSpec | `app/tools/mcp_client.py` (from Phase 0), `app/tools/mcp_bridge.py` | MCP (modelcontextprotocol) |
| 5.6 | ExtensionManager: fail-closed activation, host approval callback | `app/extensions/registry/manager.py` | — (existing, harden) |
| 5.7 | Skill benchmarking: run skill, measure latency/success, store result | `app/evaluation/tools.py` (extend) | — |

### 5.3 Exit Criteria (Phase 3 Complete)
- [ ] Install a skill from a public registry and execute it via voice.
- [ ] Connect to an MCP server (e.g., filesystem MCP) and list its tools in VESPER.
- [ ] OAuth: read Gmail inbox summary (with user consent).
- [ ] Skill uninstall removes its tools from the registry.

---

## 6. Phase 4 — Memory, Learning & Evaluation Loop (Weeks 12–14)

**Objective:** Build OpenJarvis-style trace-based learning: every action is traced, outcomes are evaluated, and the system improves over time. Plus an eval leaderboard.

### 6.1 Objectives
- Every agent turn stored as a trace (steps, tools, outcome, duration, evidence).
- LearningEngine groups successful/failed tool sequences into strategies; surfaces repeated failures.
- Eval harness: model/agent/tool evaluation on versioned datasets with energy/latency/cost metrics.
- Public-style leaderboard (local) tracking best providers/strategies per task category.
- User model deepens: preferences, goals, habits with evidence ledger and contradictions.

### 6.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 6.1 | Trace schema: every action recorded with tool names, args fingerprint (sanitized), outcome, evidence | `app/experience/store.py`, `app/experience/worker.py` | SQLite (existing) |
| 6.2 | LearningEngine: analyze traces, suggest successful strategies, flag repeated failures | `app/experience/learning.py` | — (existing, extend) |
| 6.3 | Eval harness: model/agent/tool trials on versioned JSON datasets | `app/evaluation/models.py`, `app/evaluation/results.py`, `app/evaluation/agents.py`, `app/evaluation/tools.py` | — (existing, extend) |
| 6.4 | Eval leaderboard: local JSON leaderboard, compare strategies per category | `app/evaluation/leaderboard.py` (new) | — |
| 6.5 | User model: preferences/goals/habits with confidence, contradictions, outdated assumptions | `app/user_model/service.py`, `app/user_model/store.py` | — (existing) |
| 6.6 | Knowledge engine integration: link research traces to knowledge claims | `app/knowledge/service.py` | — (existing) |
| 6.7 | Privacy: traces exclude raw prompts/outputs/credentials by default | All trace code | — |

### 6.3 Exit Criteria (Phase 4 Complete)
- [ ] A completed task produces a trace; re-running similar task suggests prior strategy.
- [ ] Eval harness runs a model trial and writes a versioned result JSON.
- [ ] Leaderboard shows at least 2 comparable strategies for one task category.
- [ ] User model stores a preference and recalls it across sessions.

---

## 7. Phase 5 — Interface, Packaging & Distribution (Weeks 15–17)

**Objective:** Give VESPER a proper desktop presence: installer, auto-update, system tray, and its own GUI (not OpenJarvis UI — VESPER's own design).

### 7.1 Objectives
- One-command installer (handles Python venv, Ollama, starter model) in ~3 minutes.
- Auto-updater for VESPER binary/code.
- System tray icon with status, wake/suspend, quick commands.
- GUI: orb interface (existing pywebview + React/Vite) polished; voice waveform + transcript + tool-action log.
- CLI: `vesper`, `vesper gui`, `vesper init --preset <name>` presets (chat-simple, deep-research, code-assistant, scheduled-monitor, minimal).

### 7.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 7.1 | Installer script (PowerShell + Python uv): venv, Ollama, starter model | `scripts/install.ps1`, `scripts/install.py` (new) | `uv`, `python-dotenv` |
| 7.2 | Auto-updater: check GitHub releases, download + replace | `app/core/lifecycle.py` (extend) | `requests`, GitHub API |
| 7.3 | System tray: status, wake/sleep, quit, quick actions | `app/ui/system_tray.py` | `pystray` (existing) |
| 7.4 | GUI polish: tool-action log, transcript, voice waveform, settings panel | `app/ui/desktop_window.py`, `edith-ui/` | React/Vite (existing) |
| 7.5 | CLI with presets | `app/main.py` (extend), `app/cli.py` (new) | `click`/`typer` |
| 7.6 | Preset bundles: `deep-research`, `code-assistant`, `scheduled-monitor`, `chat-simple`, `minimal` | `configs/presets/` (new) | YAML/JSON |

### 7.3 Exit Criteria (Phase 5 Complete)
- [ ] `scripts/install.ps1` sets up VESPER on a clean Windows machine.
- [ ] Tray icon shows VESPER status and can wake/sleep.
- [ ] `vesper init --preset code-assistant` configures the code-assistant preset.
- [ ] GUI displays tool-action log and transcript in real time.

---

## 8. Phase 6 — Autonomous Operations & Polish (Weeks 18–20)

**Objective:** Full autonomous desktop operation: continuous monitoring, self-healing, proactive suggestions, and production hardening.

### 8.1 Objectives
- Continuous operative: watches filesystem/system events and suggests/acts (with user approval).
- Proactive suggestions displayed in tray/GUI, never auto-execute destructive actions.
- Self-healing: failed tool actions auto-retry (bounded) or fall back to alternative provider.
- Production readiness: defect register updated, acceptance matrix verified, full regression green.
- Release: tagged build, changelog, documentation.

### 8.2 Technical Tasks

| # | Task | Files to create/modify | Free/Open Part |
|---|---|---|---|
| 8.1 | Continuous operative agent: event-driven, stateful, resumable | `app/agents/operative.py`, `app/agents/monitor_operative.py` (from Phase 2) | — |
| 8.2 | Proactive suggestions UI (tray + GUI): approve/reject | `app/proactive/service.py`, `app/ui/` | — (existing) |
| 8.3 | Self-healing: retry bounded (2 attempts), fallback provider on failure | `app/tools/orchestrator.py`, `app/llm/client.py` | — |
| 8.4 | Provider health monitoring + auto-failover | `app/llm/model_manager.py`, `app/voice/providers/registry.py` | — |
| 8.5 | Defect register + acceptance matrix finalized | `docs/architecture/production-readiness/defect-register.md`, `acceptance-matrix.md` | — |
| 8.6 | Full regression + live voice test green; release build | `tests/`, CI | pytest |
| 8.7 | Tagged release `v1.0.0` + changelog | Git tags, `CHANGELOG.md` | git |

### 8.3 Exit Criteria (Phase 6 Complete)
- [ ] Continuous operative can monitor a folder and suggest actions on new files.
- [ ] Failed action retries once with alternative provider before giving up.
- [ ] Full regression suite green (0 failed).
- [ ] `v1.0.0` tagged and released.

---

## 9. Technology Stack (Free / Open-Source Only)

| Layer | Recommended Part | License | Why |
|---|---|---|---|
| Language | Python 3.11+ | PSF | VESPER's existing language |
| Dependency manager | `uv` (astral-sh) | MIT/Apache | Fast installs, one-command setup |
| LLM (local) | Ollama + `edith:latest` | MIT | Local inference, no API cost |
| LLM (cloud fallback) | Groq/OpenAI-compatible, Gemini | Provider terms | Opt-in only |
| Voice STT | Indic-Transcribe-Flex (OpenVINO INT8) | Apache 2.0 | Local, EN/HI/mixed |
| Voice TTS | Piper (Lessac/Priyamvada) + edge-tts | MIT | Local offline + cloud fallback |
| Wake word | OpenWakeWord + `hey_vesper.onnx` | MIT | Local, tunable |
| Desktop GUI | pywebview + React/Vite (keep VESPER's own) | BSD/MIT | VESPER's existing UI |
| Packaging | PyInstaller / Inno Setup (Windows installer) | GPL/MIT | Standalone `.exe` |
| Auto-update | GitHub releases + `requests` | MIT | Self-hosted updates |
| Agent orchestration | LangGraph / AutoGen (optional) or custom | MIT | Custom orchestrator already exists |
| Code sandbox | `subprocess` + `tempfile` (+ Docker optional) | PSF / Apache 2.0 | Isolated execution |
| MCP | Model Context Protocol (community SDK) | MIT | 1000+ servers |
| Skills | agentskills.io standard, OpenClaw, Hermes | Apache 2.0 | Open skill registries |
| OAuth | `google-auth`, `requests-oauthlib` | Apache 2.0 | Gmail/Calendar/Tasks |
| Vector memory | SQLite + `sqlite-vec` | Apache 2.0 / public domain | Local vector search |
| Scheduler | `apscheduler` | MIT | Cron-like jobs |
| Testing | pytest | MIT | Existing test suite |

---

## 10. Safety & Guardrails (Non-Negotiable)

Since VESPER will "do anything on the system," these are mandatory:

1. **Origin isolation** — `local_interactive`, `background`, `remote`, `evaluation` origins have separate permission grants (already in `PermissionManager`).
2. **Confirmation gates** — `delete_file`, `write_file` (overwrite), `close_application`, `shutdown`, `shell_command` require one-shot confirmation bound to exact arguments, 30s TTL, consumed once.
3. **Sandboxed code execution** — CodeAct runs in a temp directory, no network by default, bounded time/memory.
4. **No silent cloud fallback** — Cloud LLM/TTS only when explicitly permitted (`VOICE_ALLOW_CLOUD_FALLBACK`, `HYBRID_TTS_ONLY_ENABLED`).
5. **Traces exclude secrets** — Raw prompts, outputs, credentials never written to traces/logs.
6. **Fail-closed** — Unknown tool, blocked risk, or missing permission → denied, not silently skipped.

---

## 11. How to Use This Plan

- **This week:** Start Phase 0. Fix open defects, enable MCP bridge, add sandbox.
- **Each phase ends with:** a git tag, updated `docs/architecture/production-readiness/` defect register and acceptance matrix, and a green full regression suite.
- **Do not skip phases** — the action layer (Phase 1) must be safe before the autonomous agent core (Phase 2) uses it.
- **UI is last** — VESPER's own pywebview/React GUI gets polished in Phase 5; functionality comes first.

---

## 12. Immediate Next Step

Begin **Phase 0, Task 0.2**: Enable and harden `app/tools/mcp_bridge.py` so VESPER can connect to MCP servers. This is the foundation for the skill marketplace (Phase 3) and the "do anything" tool surface (Phase 1).

Would you like me to start implementing Phase 0 now, beginning with the MCP bridge enablement and sandbox?
