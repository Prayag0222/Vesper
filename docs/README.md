# VESPER Documentation

This folder contains only active, authoritative documentation explaining how VESPER works, its architecture, and its production-readiness status. Repository source code and verified tests remain authoritative if any document differs.

---

## Start Here

- [VESPER Authoritative Baseline](./VESPER_BASELINE.md) — High-level overview of what VESPER is, entry points, voice pipeline & hybrid routing, memory, LLM, tools, environment variables, testing, benchmarks, and verification gaps.
- [System Maps & Debug Guides](./system-maps/README.md) — End-to-end flow diagrams, file-to-file connection tables, and manual debug checklists for [Voice](./system-maps/voice-system-map.md), [Memory](./system-maps/memory-system-map.md), [LLM Brain](./system-maps/llm-brain-map.md), and [Tools & Orchestra](./system-maps/tools-system-map.md).
- [Production Readiness Program](./architecture/production-readiness/README.md) — Defect register, acceptance matrix, architecture map, and phase 1 & 2 verification reports/benchmarks.

---

## Architecture — How VESPER Works

| Subsystem | Document |
|---|---|
| **Orchestration & Runtime** | [Intelligence Orchestration](./architecture/intelligence-orchestration.md) · [Agent Orchestration](./architecture/agent-orchestration.md) · [IA-10 Operations & Lifecycle](./architecture/ia10-operations.md) |
| **Security & Permissions** | [Authorization Policy](./architecture/authorization-policy.md) · [Extension Security](./architecture/extension-security.md) |
| **Tools & Computer Interaction** | [Universal Tool Infrastructure](./architecture/universal-tool-infrastructure.md) · [Computer Interaction](./architecture/computer-interaction.md) · [Filesystem Module](./architecture/FILESYSTEM_MODULE_ARCHITECTURE.md) · [Tool Calling Architecture](./TOOLS_CALLING_ARCHITECTURE.md) |
| **Models & Evaluation** | [Model Registry](./architecture/model-registry.md) · [Model, Agent & Tool Evaluation](./architecture/model-agent-tool-evaluation.md) |
| **Environment, Learning & Autonomy** | [Environment Intelligence](./architecture/environment-intelligence.md) · [Experience Learning & Adaptive Intelligence](./architecture/experience-learning-and-adaptive-intelligence.md) · [Planning & Decision Engine](./PLANNING_AND_DECISION_ENGINE.md) · [Knowledge Engine](./KNOWLEDGE_ENGINE.md) · [Proactive Intelligence](./PROACTIVE_INTELLIGENCE.md) · [User Model](./USER_MODEL.md) |
| **Integrations & Remote** | [Integrations](./architecture/integrations.md) · [Remote Access](./architecture/remote-access.md) |

---

## Deep Technical Guides (Voice, Memory, UI)

- [Voice v2 Architecture](./VOICE_V2_ARCHITECTURE.md) — Persistent audio capture, AEC, denoising, Silero VAD, endpointing, and STT.
- [Voice Architecture & Configuration Audit](./architecture/production-readiness/phases/phase-2/voice-architecture-and-config.md) — STT/TTS provider connection map, hybrid routing modes, and voice env vars.
- [Native OpenWakeWord System Guide](./WAKE_WORD_SYSTEM.md) — Offline wake-word framing, tuning, and testing.
- [EDITH Memory System Technical Documentation](./EDITH_Memory_System_Technical_Documentation.md) — Episodic/structured/vector memory, SQLite persistence, retrieval, and memory evaluation/testing.
- [EDITH UI Technical Documentation](./EDITH_UI_Technical_Documentation.md) — React/Vite orb UI, `pywebview` bridge, spoken-phrase highlighting, and system tray.
- [`edith-ui/README.md`](../edith-ui/README.md) · [`edith-ui/INTEGRATION.md`](../edith-ui/INTEGRATION.md) — UI build and overlay integration notes.
