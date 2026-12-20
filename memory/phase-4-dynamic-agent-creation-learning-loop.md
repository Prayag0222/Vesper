---
name: phase-4-dynamic-agent-creation-learning-loop
description: Phase 4 implementation complete — dynamic agent creation with user confirmation, experience learning loop, and smart routing for dynamic agent suggestions.
metadata:
  type: project
---

Phase 4 implemented:

## Dynamic Agent Creation (`app/agents/dynamic_agent_creator.py`)
- `DynamicAgentCreator.propose_agent()` builds a proposal (agent file, tools, model, personality) without creating anything.
- `DynamicAgentCreator.confirm_and_create()` creates the agent file in `app/agents/agents_hub/`, instantiates the agent class, registers it in `agent_hub`, and persists registration for restarts. Requires explicit user confirmation via confirmation ID.
- `DynamicAgentCreator.reject()` cancels a pending proposal.
- `DynamicAgentCreator.should_propose_agent()` returns `None` when an existing agent covers the task, otherwise suggests a kind (coding/research/automation/communication/general).
- `DynamicAgentCreator.list_pending()` lists unconfirmed proposals with expiry.
- Agent personality templates address user as "Sir" by default; strong helpful persona per agent kind.
- Nothing is created or registered without explicit user approval ("no relevant agents are there Sir do you want me to create an agent for this").

## Smart Router (`app/agents/router.py`)
- `RouteDecision` extended with `suggested_kind` field and `dynamic_agent_needed` kind.
- `_suggest_agent_kind()` maps task keywords to agent kind when no existing agent fits.
- `route()` returns `dynamic_agent_needed` + `suggested_kind` when no existing agent matches.

## Experience Learning Loop (`app/experience/learning_loop.py`)
- `record_turn()` records every assistant turn as an experience trace with outcome (succeeded/failed/denied/cancelled/timed_out).
- `_learn_from_failure()` stores mistake patterns as structured memory keyed by tools + error keyword.
- `should_avoid_approach()` returns a matching mistake pattern if an approach is known to fail — never repeat mistakes.
- `_detect_communication_style()` detects address style ("Sir"), concise vs detailed preferences.
- `_learn_from_feedback()` records positive/negative/correction feedback as preferences.
- `get_user_communication_style()` returns learned preferences.
- `ExperienceStore.record` requires verified outcome_evidence for non-unknown outcomes; learning loop downgrades unverified outcomes to "unknown".

## Wiring (`app/core/assistant.py`, `app/main.py`)
- `VesperAssistant.__init__` accepts `agent_hub`, `tool_orchestrator`, `permission_manager`.
- `respond_stream` handles `confirm <id>` / `reject <id>` commands for dynamic agent creation.
- After planner, `respond_stream` routes non-complex turns: direct chat → specialist agent → dynamic agent creation proposal ("No relevant agents are there, Sir...").
- Every turn is recorded via `default_learning_loop().record_turn(TurnOutcome(...))`.
- `main.py` wires `dynamic_agent_creator`, `learning_loop`, passes `agent_hub`/`tool_orchestrator`/`permission_manager` to `EdithAssistant`.

## Tests
- `tests/test_dynamic_agent_creator.py` — propose_agent, confirm/reject, should_propose_agent, list_pending, default_agent_creator singleton.
- `tests/test_router_dynamic_agent.py` — route() returns dynamic_agent_needed with suggested_kind, agent when existing matches, direct_chat for greetings.
- `tests/test_learning_loop.py` — record_turn success/failure, should_avoid_approach, get_user_communication_style (Sir), negative feedback.

All 37 Phase 4 + routing tests pass. All 90 Phase 4 + key existing tests pass. Pre-existing failures: test_browser_automation.py (CDP), test_filesystem_edge_cases.py (Piper TTS).