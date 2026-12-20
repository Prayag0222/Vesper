# VESPER System Maps & Debugging Guides

Visual end-to-end architecture maps, file-to-file connection tables, configuration locations, and manual debugging checklists for VESPER's core subsystems:

- [Voice System Map & Debug Guide](./voice-system-map.md) — Mic capture → Wake word → Audio processing → VAD/Endpointing → Hybrid STT → Assistant → Hybrid TTS → Playback.
- [Memory System Map & Debug Guide](./memory-system-map.md) — Foreground turn → Async workers → Extraction → SQLite v16 + Vector/Structured stores → Hybrid retrieval.
- [LLM ("Brain") System Map & Debug Guide](./llm-brain-map.md) — `EdithAssistant` → `ModelManager` (`models/llm/models.json` + `.env`) → `OllamaClient` / `OnlineLLMClient` → Tool-calling loop.
- [Tools & Orchestra System Map & Debug Guide](./tools-system-map.md) — Schema selection → `ToolOrchestrator` → `PermissionManager` → Filesystem, System, Screen OCR, Headless Search, Chrome CDP, and MCP/Plugins.
