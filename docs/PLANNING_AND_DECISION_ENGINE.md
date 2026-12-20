# VESPER Planning and Decision Engine

## Scope

Phase 12 extends the existing planning foundation with controlled goal
decomposition, evidence references, progress history, and approved replanning.
Planning is separate from task execution: the service does not perform tasks,
call tools, train models, or autonomously activate strategy changes.

## Goal proposals and approval

`propose_plan(...)` stores a proposed breakdown as a draft. An optional,
caller-provided `decomposer` can power `propose_from_goal(...)`; its output is
still only a draft. Proposals preserve the original goal wording, proposed
milestones, task priorities and due dates, dependencies, missing information,
uncertainties, and evidence-backed blockers. No proposal changes an active
plan until `approve_proposal(...)` references an existing user message.
Rejected and approved proposals remain in the proposal history, and an
approved plan exposes its source proposal's missing information and
uncertainties.

A proposal's `known_blockers` require an explicit evidence reference. Possible
obstacles belong in `uncertainties` and are not stored as established facts.
The service does not invent risk evidence or verify caller-supplied claims.
Decision comparisons similarly preserve caller-supplied criteria, scores,
risk notes, recommendations, and selection rationale; rankings are arithmetic
over those inputs.

## Evidence and progress

`link_planning_evidence(...)` attaches references to existing structured
memories, experience traces, knowledge claims, User Model inferences, or
Learning candidates. It does not duplicate their contents. A task can be
marked done only with evidence linked to that task, and only if its direct and
transitive dependencies are done and it has no open blockers. The evidence link records a
source reference; the service does not judge whether the evidence proves the
task was completed. Callers must only submit trustworthy evidence.

Task status changes are retained in `plan_task_events`, including the
completion evidence reference and optional rationale. Due dates are compared
with a caller-selected `as_of` date (or the current local date) to expose
overdue unfinished tasks. Missing dates are not overdue; malformed legacy dates
are exposed as invalid and are not treated as overdue. A task is never inferred complete from its due date
or from the absence of blockers. Blockers default to uncertain unless evidence
is attached.

During the v11-to-v12 migration, each existing task receives one baseline
event recording its current status; earlier status transitions were not
available in the old schema and are not reconstructed.

## Replanning and decisions

A revised proposal can reference an active plan. Approval validates that the
prior plan is still active, keeps its tasks and history, marks it on hold, and
links it to the newly approved plan. A stale proposal cannot replace a plan
that has changed since the proposal was created. The earlier plan remains
readable through the service. The service prevents two active plans with the
same whitespace-normalized, case-insensitive goal text. Each user approval
message can approve at most one proposal.

`compare_options(...)` requires explicit criteria with positive weights and
direction (`higher` or `lower`), caller-supplied 1–5 scores, and optional risk
notes. It recommends a unique highest score only. `record_choice(...)` keeps
the user's selection and rationale separate from the arithmetic recommendation.

## Storage and compatibility

Schema version 12 adds proposal/task/dependency tables, typed evidence links,
task status events, and additive goal/version and blocker metadata columns to
the existing SQLite planning tables. Existing plan, task, decision, and
evidence records are retained. The legacy `planning_evidence` API remains
available for memory and experience references on plans and decisions.

## Limitations

- Goal decomposition is only available through a caller-provided structured
  suggestion adapter; there is no built-in LLM call.
- Missing-information and uncertainty entries are suggestions supplied by the
  caller/decomposer, not verified analyses.
- Evidence references preserve provenance but do not establish truth by
  themselves.
- The service does not automatically retrieve personal memory or knowledge,
  discover risks, monitor due dates, send reminders, or execute tasks.
- No proposal, inference, recommendation, or strategy is silently promoted to
  a confirmed fact or action.

`tests/test_planning_engine.py` uses temporary SQLite databases to cover
proposals and approval, dependencies, uncertainty and blockers, evidence-gated
completion, progress history, overdue dates, replanning, decisions, and schema
migration compatibility.


---

## LLM-Guided File Organization (`app/planning/file_organization.py`)

Plans semantic file organization without hardcoded filename-to-folder sorting, using `ToolOrchestrator`, `PermissionManager`, filesystem tools, and read-only verification:

1. Resolves and authorizes the organization root.
2. Discovers bounded folders/files via `list_folder` and collects bounded previews via `inspect_file` / `read_file`.
3. Sends one JSON planning pass to `generate_for_task` (for Ollama `/api/chat`, uses native JSON Schema `format` with at most one correction pass on schema/path validation failure).
4. Validates the plan locally against approved roots, discovery evidence, conflicts, and dependency rules. Supported operations are `create_directory`, `move_file`, and `move_directory` (no overwrites, shell commands, or paths outside approved roots).
5. Dispatches through `ToolOrchestrator` (retaining central confirmation requirements; LLM-supplied `confirmed=true` cannot bypass authorization) and independently verifies via read-only tools.
