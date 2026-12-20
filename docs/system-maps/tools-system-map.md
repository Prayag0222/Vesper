# Tools & Orchestra System — End-to-End Map, File Connections & Debug Guide

## 1. End-to-End Tool Execution Flow (Start to Finish)

```mermaid
flowchart TD
    LLM[app/llm/client.py / llm/online_client.py<br/>Native Tool-Calling Loop] -->|1. Get bounded schemas| REG[app/tools/registry.py<br/>+ base.py: domain-balanced selection]
    LLM -->|2. Need more tools?| DISC[discover_tools<br/>Expands schemas mid-turn]
    LLM -->|3. ToolCall| NORM[app/tools/provider_normalization.py<br/>Normalize Ollama/OpenAI/Gemini calls]
    NORM --> ORCH[app/tools/orchestrator.py<br/>ToolOrchestrator.execute]
    ORCH --> PERM[app/tools/permissions.py<br/>PermissionManager.decision]

    PERM -->|deny| DENY[Return Permission Error]
    PERM -->|confirm| CONF[Return confirmation_required + token]
    PERM -->|allow| EXEC{Domain Dispatch}

    EXEC -->|Filesystem| FS[app/tools/filesystem/*<br/>create/read/write/rename/move/delete/list_folder]
    EXEC -->|System, Apps, Reminders| SYS[app/tools/system_tools.py<br/>app_discovery.py, proactive/service.py]
    EXEC -->|Models| MOD[app/tools/model_tools.py<br/>get_active_model / list_available_models / switch_model]
    EXEC -->|Screen OCR| SCR[app/tools/screen_tools.py<br/>RapidOCR + desktop_interaction.py]
    EXEC -->|Headless Web & Chrome| BRW[app/tools/browser_tools.py<br/>browser_automation.py, browser_session.py, browser_adapter.py]
    EXEC -->|Desktop UIA| UIA[app/tools/windows_uia.py<br/>+ desktop_interaction.py]
    EXEC -->|MCP / Plugins| MCP[app/tools/mcp_bridge.py<br/>+ app/integrations/manager.py]
```

---

## 2. File-to-File Connections

| Subsystem | Files | Connects To | Role |
|---|---|---|---|
| **Contracts & Registry** | [contracts.py](file:///d:/Edith/app/tools/contracts.py), [base.py](file:///d:/Edith/app/tools/base.py), [registry.py](file:///d:/Edith/app/tools/registry.py) | `OllamaClient`, `OnlineLLMClient`, `ToolOrchestrator` | Defines `ToolSpec`, `ToolCall`, `ToolResult`; domain-balanced schema selection + `discover_tools` |
| **Orchestrator & Security** | [orchestrator.py](file:///d:/Edith/app/tools/orchestrator.py), [permissions.py](file:///d:/Edith/app/tools/permissions.py), [provider_normalization.py](file:///d:/Edith/app/tools/provider_normalization.py), [structured_fallback.py](file:///d:/Edith/app/tools/structured_fallback.py) | All tool modules | Central validation, authorization (`allow` / `confirm` / `deny`), execution, and timeout/cancellation |
| **Filesystem** | [app/tools/filesystem/](file:///d:/Edith/app/tools/filesystem/__init__.py) (`path_validation.py`, `file_operations.py`, `directory_operations.py`, `editing.py`, `copy_move.py`, `deletion.py`, `atomic_operations.py`, `locking.py`) + [file_tools.py](file:///d:/Edith/app/tools/file_tools.py) | `PermissionManager.approved_roots` | Safe CRUD, `rename_file`, `move_file`, `list_folder` (including `D:`/`D:\` drive roots), atomic locked writes |
| **System, Apps & Reminders** | [system_tools.py](file:///d:/Edith/app/tools/system_tools.py), [app_discovery.py](file:///d:/Edith/app/tools/app_discovery.py), [media_tools.py](file:///d:/Edith/app/tools/media_tools.py), [writing_tools.py](file:///d:/Edith/app/tools/writing_tools.py), [development_tools.py](file:///d:/Edith/app/tools/development_tools.py) | `app/environment/context.py`, `app/proactive/service.py` | App launching, `open_camera`, `get_live_context`, `set_reminder`/`set_alarm`/`list_reminders`/`cancel_reminder`, volume/brightness/media, `codeact_python` (isolated `python -I` workspace runner) |
| **Screen & Desktop UIA** | [screen_tools.py](file:///d:/Edith/app/tools/screen_tools.py), [desktop_interaction.py](file:///d:/Edith/app/tools/desktop_interaction.py), [windows_uia.py](file:///d:/Edith/app/tools/windows_uia.py) | `RapidOCR`, Windows UIA | Screen capture + cached `RapidOCR` text extraction, HWND-targeted window/control actions |
| **Web Search & Chrome** | [browser_tools.py](file:///d:/Edith/app/tools/browser_tools.py), [browser_automation.py](file:///d:/Edith/app/tools/browser_automation.py), [browser_session.py](file:///d:/Edith/app/tools/browser_session.py), [browser_adapter.py](file:///d:/Edith/app/tools/browser_adapter.py) | `httpx`, Playwright CDP (`contexts[0]`), `windows_uia.py` | `headless_search`, SSRF-hardened `fetch_webpage`, `open_chrome`, Chrome-first `play_youtube` (with web fallback gate), `browser_switch_tab`, page navigation/reading |
| **Models** | [model_tools.py](file:///d:/Edith/app/tools/model_tools.py) | `app/llm/model_manager.py` | `get_active_model`, `list_available_models`, `switch_model` |
| **Reasoning, Skills, Agents & Optimization** | [app/tools/registry.py](file:///d:/Edith/app/tools/registry.py), [skill_builder.py](file:///d:/Edith/app/extensions/registry/skill_builder.py), [agent.py](file:///d:/Edith/app/agents/agent.py), [learning.py](file:///d:/Edith/app/experience/learning.py) | `app/extensions/skills/`, `app/extensions/manifests/` | `think`, `list_skills`, `create_skill`, `import_skill` (`SKILL.md` / JSON), `create_agent_profile`, `delegate_to_agent`, `agent_message` (`AgentHub` + `CodingAgent`), `optimize_skill` |
| **MCP & Plugins** | [mcp_bridge.py](file:///d:/Edith/app/tools/mcp_bridge.py), [mcp_servers/local_demo_server.py](file:///d:/Edith/mcp_servers/local_demo_server.py), [app/integrations/manager.py](file:///d:/Edith/app/integrations/manager.py) | `ToolRegistry`, `VESPER_MCP_SERVERS_CONFIG` | Host-approved `stdio` & `Streamable HTTP` MCP servers + plugin connector tool registration |

---

## 3. Where to Change Settings & Add Tools/MCP Servers

| What You Want to Change | File / Variable |
|---|---|
| Register or modify a built-in tool | [app/tools/registry.py](file:///d:/Edith/app/tools/registry.py) |
| Adjust allowed paths, confirmation rules, or local auto-allow | [app/tools/permissions.py](file:///d:/Edith/app/tools/permissions.py) (`VESPER_AUTHORIZED_WORKSPACES` env var) |
| Connect external MCP servers (Gmail, Calendar, etc.) | Set `VESPER_MCP_SERVERS_CONFIG` in `.env` pointing to your MCP config JSON ([mcp_bridge.py](file:///d:/Edith/app/tools/mcp_bridge.py)) |

---

## 4. Manual Debug Checklist

1. **Tool not being called by the LLM**:
   - Check it is registered in [app/tools/registry.py](file:///d:/Edith/app/tools/registry.py) and included in `registry.get_schemas(...)` or reachable via `discover_tools`.
   - Check `PermissionManager.decision()` is not returning `"deny"` for the execution origin.
2. **Drive/folder listing or file creation blocked**:
   - Verify the target path is inside `PermissionManager.approved_roots` or `readable_drive_roots` (for `list_folder("D:")`/`"D:\\"`).
3. **Chrome automation not acting on your open Chrome window**:
   - Ensure Chrome is running with CDP (`--remote-debugging-port=9222`) or launched via `open_chrome`, so `browser_session.py` attaches to `contexts[0]`.
4. **Run automated tool & orchestra tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_orchestra_production_upgrades.py tests/test_universal_tool_infrastructure.py tests/test_tool_authorization.py tests/test_browser_automation.py tests/test_atomic_filesystem.py -q
   ```
