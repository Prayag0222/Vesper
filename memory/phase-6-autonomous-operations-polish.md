---
name: phase-6-autonomous-operations-polish
description: Phase 6 complete — Continuous Operative Agent + Provider Health Monitor (self-healing), wired into main.py startup.
metadata:
  type: project
---

Phase 6 — Autonomous Operations & Polish complete:

## Continuous Operative Agent (`app/agents/operative.py`)
- Watches configurable directories (default: home Documents + Desktop) for created/modified files
- Proposes read/inspect actions via PROACTIVE_SUGGESTION event (tray/GUI asks user)
- User approves via `confirm <proposal_id>` / rejects via `reject <proposal_id>`
- Never auto-executes destructive actions — all execution through ToolOrchestrator + PermissionManager
- Bounded polling (15s default), cooldown per file, 5-minute proposal expiry
- Fail-closed: watcher failures logged, operative keeps running

## Provider Health Monitor (`app/llm/provider_health.py`)
- Tracks per-provider health from real success/failure observations
- Observe-only by default (auto_failover opt-in via preset `enable_auto_failover` or `VESPER_AUTO_FAILOVER`)
- Bounded retries: max 2 per failing call, then reports unhealthy
- Fail-closed: if no healthy alternative, active provider stays and error surfaced honestly
- `should_failover()`, `retry_count_for()`, `report()` for UI/logging

## Wiring into main.py
- `operative = default_operative(...)` started at startup, cleaned up on shutdown
- `health_monitor = default_provider_health_monitor(...)` started at startup
- Operative enabled/disabled via preset `enable_operative` (default True)

## Next / Remaining
- Eval leaderboard (Phase 6 §6.3): model/agent/tool evaluation on versioned datasets with local leaderboard
- All Phases 0-6 now complete per master plan.