# OpenJarvis Competitor Analysis — Deep Analysis vs VESPER

**Source:** https://github.com/open-jarvis/OpenJarvis  
**Date analyzed:** 2026-12-19  
**OpenJarvis stats:** 22.7k stars, 5.6k forks, 1,463 commits, 67 open issues, 99 open PRs  
**License:** Apache 2.0  
**Research citation:** arXiv 2605.1712  

---

## 1. OpenJarvis Overview

OpenJarvis is "Personal AI, On Personal Devices" — a local-first personal AI framework from **Stanford's Hazy Research and Scaling Intelligence Lab**. Its stated goal is to run personal AI agents on-device by default, calling the cloud only when necessary, serving as both a research platform and production foundation for local AI.

**Three core design ideas:**
1. Shared primitives for on-device agents
2. Evaluations that treat energy, FLOPs, latency, and cost as first-class constraints alongside accuracy
3. A learning loop that improves models using local trace data

**Installation:** One-command installers for macOS/Linux/WSL2 (`curl | bash`) and native Windows (`irm | iex`), handling uv, Python venv, Ollama, and a starter model in ~3 minutes on broadband. Commands: `jarvis`, `jarvis gui`, `jarvis init --preset <name> --force`.

**Presets:** `morning-digest-mac/linux/minimal`, `deep-research`, `code-assistant`, `scheduled-monitor`, `chat-simple`.

---

## 2. OpenJarvis Architecture & Capabilities

### Execution modes (8 built-in agents across 3 modes)

| Mode | Agents | Description |
|---|---|---|
| On-demand | `simple` | Single-turn chat |
| On-demand | `orchestrator` | Multi-turn reasoning with auto tool selection |
| On-demand | `native_react` | ReAct loop |
| On-demand | `native_openhands` | CodeAct Python execution |
| Scheduled | `morning_digest` | Daily briefing with TTS audio |
| Continuous | `monitor_operative` | Persistent autonomous monitoring |
| Continuous | `operative` | Persistent autonomous agent with state management |

**Key capabilities:**
- Multi-hop research with citations across web and local docs
- Code execution, file I/O, shell access
- Gmail/Calendar/Tasks OAuth integration
- Skills system importing from:
  - Hermes Agent (~150 skills)
  - OpenClaw (~13,700 skills)
  - Any GitHub repo via "agentskills.io open standard"
- Skills can be installed, synced, optimized (DSPy policy), and benchmarked
- TTS-enabled morning digests from email, calendar, health, and news

### Python package structure (`src/openjarvis/`)

| Folder | Purpose |
|---|---|
| `a2a` | Agent-to-agent communication |
| `agents` | Agent implementations (orchestrator, operative, deep_research, morning_digest, native_react, native_openhands, proactive_agent, scheduler, simple, tool_resolver, etc.) |
| `analytics` | Data analysis components |
| `bench` | Benchmarking tools |
| `channels` | Communication channel handlers |
| `cli` | Command-line interface |
| `connectors` | External service integrations |
| `core` | Core functionality (config, credentials, events, ollama_host, registry, network, paths, types, utils) |
| `daemon` | Background service code |
| `engine` | Processing engine |
| `evals` | Evaluation utilities |
| `intelligence` | AI/intelligence features |
| `learning` | Machine learning components |
| `mcp` | Model Context Protocol support |
| `memory` | Memory management (extractor, service, store) |
| `mining` | Data mining tools |
| `operators` | Operation handlers |
| `prompt` | Prompt templates and engineering |
| `recipes` | Example workflows/use cases |
| `sandbox` | Isolated execution environment |
| `scheduler` | Task scheduling |
| `security` | Security features |
| `server` | Web/server components |
| `sessions` | Session management |
| `skills` | Agent skills and capabilities |
| `speech` | Speech processing |
| `system` | System utilities |
| `telemetry` | Monitoring and telemetry |
| `traces` | Distributed tracing/logging |
| `workflow` | Workflow definitions |

**Top-level files:** `__init__.py`, `_rust_bridge.py` (bridge to Rust components), `sdk.py` (Python SDK entry point)

### Desktop GUI

- **Tauri** desktop app (`desktop/src-tauri`) — Rust-based, produces `.exe/.dmg/.deb/.rpm/.AppImage`
- **Node.js 22+** frontend for the graphical browser interface
- Auto-update documentation (`docs/desktop-auto-update.md`)

### Tech stack

- Python (managed via `uv`)
- Rust extension
- Ollama for local LLM
- Node.js 22+ for GUI
- Tauri for desktop GUI packaging

### Documentation structure (`docs/`)

architecture, assets, deployment, design, development, getting-started, includes, javascripts, learning, overrides, showcase, stylesheets, testing, tutorials, user-guide, plus top-level files (desktop-auto-update.md, downloads.md, gen_install_script.py, gen_ref_pages.py, index.md, leaderboard.md, telemetry.md)

---

## 3. VESPER Current State (for comparison)

**Source:** Local `docs/` folder (cleaned, reorganized 2026-12-19)

**Key docs kept:**
- `VESPER_BASELINE.md` — authoritative baseline of current codebase
- `VOICE_V2_ARCHITECTURE.md` — voice pipeline (v2)
- `WAKE_WORD_SYSTEM.md` — OpenWakeWord wake word
- `EDITH_Memory_System_Technical_Documentation.md` — memory system
- `EDITH_UI_Technical_Documentation.md` — UI (pywebview + React/Vite + pystray)
- `KNOWLEDGE_ENGINE.md` — external document knowledge
- `PLANNING_AND_DECISION_ENGINE.md` — planning
- `PROACTIVE_INTELLIGENCE.md` — proactive intelligence
- `TOOLS_CALLING_ARCHITECTURE.md` — tool calling
- `USER_MODEL.md` — user model
- `architecture/` — subsystem docs (intelligence-orchestration, agent-orchestration, authorization-policy, extension-security, universal-tool-infrastructure, computer-interaction, filesystem, environment-intelligence, experience-learning, model-registry, model-agent-tool-evaluation, integrations, remote-access)
- `architecture/production-readiness/` — defect register, acceptance matrix, architecture map, phases

**VESPER capabilities (from docs):**
- Offline-first, hybrid-capable Windows desktop voice assistant
- Continuous wake-word listening (hey_vesper.onnx via OpenWakeWord)
- Multi-stage audio preprocessing (AEC, denoiser, AGC, speaker gate, Silero VAD, adaptive endpointing)
- Modular STT/TTS provider registries with hybrid routing (offline-only, local-preferred, cloud-allowed)
- Local LLM via Ollama (edith:latest default) + optional cloud providers
- SQLite-backed conversational, structured, vector memory with background workers
- Governed tool execution (filesystem, system, Windows UIA, browser via Playwright, MCP bridge) + extensions
- Desktop UI (pywebview + React/Vite edith-ui + pystray system tray)
- Agent planning (Planner, ExecutionEngine, Verifier), experience learning, proactive service, user model
- Production-readiness program with defect register (D-01–D-10), acceptance matrix, phase-based roadmap

---

## 4. Feature Comparison: OpenJarvis vs VESPER

| Capability | OpenJarvis | VESPER | Gap / Assessment |
|---|---|---|---|
| **Primary interface** | Voice + GUI desktop app (Tauri) | Voice-first desktop (pywebview) | VESPER voice-centric; OpenJarvis GUI-centric |
| **Local-first** | Yes (on-device by default) | Yes (offline-first) | Comparable |
| **Cloud fallback** | Optional cloud | Optional cloud (ONLINE_API_*, GEMINI) | Comparable |
| **Wake word** | Not highlighted | hey_vesper.onnx via OpenWakeWord | VESPER has dedicated wake-word system; OpenJarvis not documented |
| **STT/TTS** | Speech module exists | Full provider registry: Indic STT, Piper/PocketHindi/Edge TTS, hybrid routing | **VESPER ahead** — production STT/TTS routing live |
| **LLM providers** | Ollama | Ollama + OnlineLLMClient + Gemini | Comparable |
| **Agents / modes** | 8 agents: simple, orchestrator, native_react, native_openhands, morning_digest, monitor_operative, operative | VesperAssistant + Planner + ExecutionEngine + Verifier + OrchestrationController | OpenJarvis has more agent modes (continuous/scheduled); VESPER more turn-based |
| **Scheduled/continuous agents** | morning_digest, monitor_operative, operative | ProactiveService (reminders, event suggestions, one-time) | **OpenJarvis ahead** — persistent autonomous agents |
| **Multi-hop research w/ citations** | deep_research agent | Not documented as built-in | **OpenJarvis ahead** |
| **Code execution / shell / file I/O** | native_openhands (CodeAct Python), sandbox | system_tools, file_tools, development adapter | Comparable, OpenJarvis more integrated |
| **OAuth integrations** | Gmail/Calendar/Tasks | Not documented | **OpenJarvis ahead** |
| **Skills system / marketplace** | Yes — Hermes (~150), OpenClaw (~13,700), agentskills.io standard | ExtensionManager (manifest-based, fail-closed, no auto-activation) | **OpenJarvis ahead** — active skill marketplace |
| **Memory** | memory/ (extractor, service, store) + traces + learning loop | SQLite memory (structured/vector/episodic), BackgroundMemoryWorker, extractor, user model | Comparable; OpenJarvis has trace-based learning loop |
| **Evaluation/benchmarking** | evals + bench + leaderboard (energy, FLOPs, latency, cost as first-class) | Production readiness: defect register, acceptance matrix, benchmarks | **OpenJarvis ahead** — built-in evaluation leaderboard |
| **MCP support** | mcp/ module | mcp_bridge.py (disabled, fail-closed) | **OpenJarvis ahead** — active MCP support |
| **Desktop GUI packaging** | Tauri (Rust) — .exe/.dmg/.deb/.rpm/.AppImage, auto-update | pywebview + pystray, Start_EDITH.bat / start_edith.vbs | **OpenJarvis ahead** — cross-platform packaged desktop app |
| **CLI** | `jarvis`, `jarvis gui`, `jarvis init --preset` | `python -m app.main`, Start_EDITH.bat | OpenJarvis has richer CLI with presets |
| **One-command install** | Yes (~3 min broadband) | No documented one-command install | **OpenJarvis ahead** |
| **Presets / profiles** | deep-research, code-assistant, scheduled-monitor, chat-simple, minimal | Not documented | **OpenJarvis ahead** |
| **Production readiness program** | leaderboard.md, telemetry.md | Defect register, acceptance matrix, phase-based (D-01–D-10) | **VESPER ahead** — formal defect tracking |
| **Voice pipeline (v2)** | speech/ module | Full v2 pipeline: AEC, denoiser, VAD, endpointing, STT registry, TTS registry, hybrid routing | **VESPER ahead** — production voice pipeline |
| **Authorization / permissions** | security/ module | PermissionManager, origin isolation, risk tiers, confirmation flow | Comparable; VESPER more formalized |
| **Extensions** | skills system | ExtensionManager (manifest-based, host-controlled activation) | Comparable; different models |
| **Remote access** | Not highlighted | RemoteAccessService (optional HTTPS, loopback) | VESPER has documented remote access |
| **Knowledge engine** | Not highlighted | KNOWLEDGE_ENGINE.md — external document knowledge with provenance | VESPER has documented knowledge engine |
| **User model / profile** | Not highlighted | USER_MODEL.md — structured memories + evidence ledger + inferences | VESPER has documented user model |
| **Planning & decision** | Not highlighted | PLANNING_AND_DECISION_ENGINE.md — proposals, evidence-gated completion, replanning | VESPER has documented planning engine |
| **Proactive intelligence** | proactive_agent | PROACTIVE_INTELLIGENCE.md — objective review, fail-closed tool gate, consented reminders | Comparable |

---

## 5. Key Strengths of OpenJarvis (VESPER gaps)

1. **Packaged desktop application** — Tauri-based cross-platform GUI with auto-update and one-command installers (.exe/.dmg/.deb/.rpm/.AppImage). VESPER relies on pywebview + batch scripts with no installer.
2. **Continuous & scheduled autonomous agents** — `operative`, `monitor_operative`, `morning_digest` run persistently or on schedule. VESPER's proactive service is reminder/event-based, not persistent autonomous agents.
3. **Active skill marketplace** — imports from Hermes (~150 skills), OpenClaw (~13,700 skills), and any GitHub repo via agentskills.io open standard. Skills installable, syncable, DSPy-optimized, benchmarkable. VESPER's ExtensionManager is manifest-based with no public skill marketplace.
4. **Built-in evaluation leaderboard** — evals/bench treat energy, FLOPs, latency, cost as first-class constraints; public leaderboard. VESPER has benchmark scripts but no integrated leaderboard.
5. **MCP support** — active `mcp/` module. VESPER's MCP bridge is disabled/fail-closed.
6. **Deep research agent with citations** — `deep_research` does multi-hop research with citations. VESPER has no documented deep-research agent.
7. **OAuth integrations** — Gmail/Calendar/Tasks. VESPER has no documented OAuth.
8. **CLI with presets** — `jarvis init --preset <name>` for quick setup profiles. VESPER has no preset system.
9. **Trace-based learning loop** — improves models using local trace data. VESPER has LearningEngine but less integrated with traces.
10. **Research-backed** — Stanford Hazy Research, arXiv paper, active community (22.7k stars, 99 open PRs).

---

## 6. Key Strengths of VESPER (OpenJarvis gaps)

1. **Production voice pipeline** — Full v2 voice pipeline with STT/TTS provider registries, hybrid routing (offline-only/local-preferred/cloud-allowed), live-tested Indic STT, wake-word system with OpenWakeWord tuning guide. OpenJarvis has a `speech/` module but no documented production voice routing.
2. **Production-readiness program** — Formal defect register (D-01–D-10), acceptance matrix, phase-based roadmap, verified test suites (567+ tests passing). OpenJarvis has benchmarks but no formal defect tracking.
3. **Authorization & permission model** — Formal PermissionManager with origin isolation (local_interactive/background/remote/evaluation), risk tiers (normal/confirm/blocked), one-shot confirmation, host-controlled grants. More formalized than OpenJarvis's security/ module.
4. **Knowledge engine + user model + planning engine** — Documented external knowledge with provenance, user model with evidence ledger and inferences, planning engine with evidence-gated completion and replanning. OpenJarvis doesn't highlight these.
5. **Remote access service** — Optional HTTPS remote access with enrollment, session auth, HMAC signatures, revocation. OpenJarvis doesn't highlight remote access.
6. **Wake-word system** — Dedicated OpenWakeWord wake-word detector with tuning procedure. OpenJarvis doesn't document wake word.

---

## 7. Recommendations — What VESPER Should Update / Add

### High priority

1. **Packaged desktop installer & auto-update**
   - VESPER currently launches via `Start_EDITH.bat` / `start_edith.vbs` + pywebview. OpenJarvis uses Tauri with cross-platform installers and auto-update. Consider evaluating Tauri or a similar packaged approach for easier distribution.

2. **Continuous & scheduled autonomous agents**
   - Add persistent `operative`/`monitor_operative`-style agents and scheduled agents (morning digest) beyond the current reminder-based ProactiveService.

3. **Skill marketplace / skill imports**
   - Extend ExtensionManager to support importing skills from public registries (Hermes, OpenClaw, agentskills.io standard) with install/sync/benchmark lifecycle.

4. **Built-in evaluation leaderboard**
   - Add an integrated evaluation harness with leaderboard tracking energy, FLOPs, latency, cost alongside accuracy (OpenJarvis treats these as first-class constraints).

5. **MCP support (enabled)**
   - Activate and harden the MCP bridge (currently disabled/fail-closed) with trusted risk classification and central dispatch.

6. **Deep research agent with citations**
   - Add a multi-hop research agent that cites sources across web and local documents.

### Medium priority

7. **OAuth integrations** — Gmail/Calendar/Tasks OAuth for connected services.
8. **CLI presets / profiles** — `vesper init --preset <name>` for quick setup (deep-research, code-assistant, scheduled-monitor, chat-simple, minimal).
9. **Trace-based learning loop** — Deepen integration between experience traces and model improvement (local trace data → model optimization).
10. **One-command install** — Streamlined installer handling uv/venv, Ollama, starter model.

### Lower priority / maintain advantage

11. **Preserve VESPER's voice pipeline advantage** — Continue investing in the v2 voice pipeline (STT/TTS registries, hybrid routing, wake word) where VESPER leads OpenJarvis.
12. **Preserve production-readiness program** — Keep the defect register, acceptance matrix, and phase-based roadmap as a differentiator for enterprise/production use.
13. **Preserve authorization model** — Keep the formal PermissionManager/origin-isolation model as a security differentiator.
14. **Preserve knowledge engine + user model + planning engine** — These are unique VESPER strengths OpenJarvis doesn't highlight.

---

## 8. Strategic Positioning

VESPER is **voice-first, production-oriented, Windows desktop-focused** with a formal production-readiness program, strong authorization model, and documented knowledge/user/planning engines. OpenJarvis is **research-first, GUI-centric, cross-platform** with a large skill marketplace, continuous/scheduled autonomous agents, built-in evaluation leaderboard, and strong community momentum (22.7k stars).

**VESPER should not try to become OpenJarvis.** Instead, it should selectively adopt OpenJarvis's proven patterns (packaged installer, autonomous agents, skill marketplace, evaluation leaderboard, MCP, deep research) while doubling down on its voice pipeline, production-readiness, authorization, and knowledge/user/planning strengths where it leads.

---

## 9. Suggested Next Steps

1. Review `app/voice/` and `app/voice_v2/` to confirm the voice pipeline advantage is production-ready.
2. Evaluate Tauri vs pywebview for a future packaged desktop release.
3. Design a skill import subsystem for ExtensionManager (Hermes/OpenClaw/agentskills.io).
4. Add an evaluation harness + leaderboard tracking energy/FLOPs/latency/cost.
5. Plan autonomous agent modes (operative, monitor_operative, scheduled morning digest).
6. Activate and harden MCP support.
7. Add a deep research agent with citations.
