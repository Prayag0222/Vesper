---
name: phase-5-interface-packaging-distribution
description: Phase 5 complete — CLI with presets, PowerShell installer, auto-updater, preset wiring into main.py.
metadata:
  type: project
---

Phase 5 — Interface, Packaging & Distribution complete:

## CLI (`app/cli.py`)
- `vesper start [--no-gui] [--preset X]` — start VESPER assistant
- `vesper gui [--preset X]` — start with GUI window
- `vesper init --preset <name>` — initialize preset config (`configs/active_preset.json`)
- `--version` / `-V` — show version (1.0.0-dev)
- Uses argparse (stdlib) — no new dependencies

## Preset bundles (`configs/presets/`)
5 bundles: `chat-simple`, `code-assistant`, `deep-research`, `scheduled-monitor`, `minimal`
Each specifies: enabled/disabled agents, allowed/blocked tools, cloud fallback, internet tools, Google connectors, MCP, skills marketplace, proactive suggestions, voice mode, address_user_as ("Sir"), personality style, learning, dynamic agent creation.

## Wiring into main.py
- `_load_active_preset()` loads `configs/active_preset.json`
- `_agents_enabled_by_preset()` maps preset to per-agent enablement
- `register_all()` now accepts `per_agent_enabled` overrides
- Auto-update check wired in (fail-closed, opt-in via `VESPER_AUTO_UPDATE`/preset)

## PowerShell installer (`scripts/install.ps1`)
- Validates PowerShell 5.1+, Python 3.11+
- Installs `uv`, creates `.venv`, installs dependencies
- Installs/starts Ollama, pulls `edith:latest` model
- Builds React/Vite frontend (`edith-ui/dist`)
- Creates `.env` from `.env.example` if missing
- Writes `active_preset.json` (default: chat-simple)
- Fail-closed, idempotent, syntax-validated

## Auto-updater (`app/core/auto_updater.py`)
- GitHub release check via API (fail-closed on network/parse errors)
- Download + stage update asset
- Opt-in via `VESPER_AUTO_UPDATE` env var or preset `enable_auto_update`

All 37 Phase 4 + routing tests pass. All Phase 5 imports verified.