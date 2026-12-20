# IA-08 Agent Orchestration

## Execution model

`VesperAssistant` sends action-shaped requests to `ExecutionEngine`; conversational requests continue through the configured LLM response path. Ambiguous requests remain in the existing task lifecycle as `AWAITING_CLARIFICATION`. The engine asks `Planner` for a bounded JSON `ExecutionPlan`; the planner receives only schemas currently exposed by the shared `ToolOrchestrator` and cannot invoke handlers. Plan contracts validate step IDs, dependencies, acyclic ordering, declarative conditions, and bounded `$ref` data bindings.

The engine rechecks tool availability, risk and host permissions immediately before each dispatch. It calls only the existing `ToolOrchestrator`, which validates schemas and applies the central confirmation policy. IA-07 desktop and browser capabilities therefore retain their existing interaction permissions and confirmation requirements. A confirmation token resumes the paused in-process task and authorizes only its queued call. Rejection, expiry or lost process state does not authorize later steps.

For conversational requests, memory context uses the assistant's explicitly injected memory service when present, otherwise the active conversation's memory service. The conversation flushes queued persistence before this retrieval.

## Verification and recovery

Read-only steps require a successful orchestrator result. Every side-effecting step must declare an independent verification call using a registered, available, authorized read-only tool, plus at least one bounded assertion (`equals`, `not_equals`, `contains`, `exists`, or `truthy`). The verifier uses observation output rather than model-authored completion claims. The task is complete only after every non-skipped step passes its required verification.

Execution is sequential and dependency aware. Conditions inspect only a declared dependency's status. Retries are limited to two attempts for explicitly retry-safe read-only steps. Side effects are not retried automatically. Plans contain at most 12 steps, replanning is bounded to two rounds, and task execution is capped at ten minutes. Cancellation is checked between steps; handler timeouts and cooperative cancellation remain enforced by the existing tool contracts.

## Lifecycle, persistence and privacy

The engine reuses `OrchestrationController`, `EventBus`, and `PlanningService`. Lifecycle events report step progress, authorization waits, failures, cancellation and final status. SQLite checkpoints store the goal, sanitized step descriptions, tool names, dependency edges, argument fingerprints, current status and short verification summaries. Raw arguments and tool outputs are not persisted. A process restart loses one-shot confirmation tokens and transient output bindings. `ExecutionEngine.resume(task_id, llm=...)` replans from the stored goal, skips previously verified steps, and requires fresh authorization. If a remaining step needs an output that was intentionally not persisted, execution stops safely and requires a new user request or observation.

## Configuration and limitations

The current defaults are fixed in `ExecutionEngine`: 12 planned steps, at most two replans, two attempts for retry-safe read-only steps, and a ten-minute task limit. No parallel execution or adaptive model routing is introduced. Action-intent recognition in the assistant is deliberately conservative; the planner may return no valid plan, in which case VESPER reports that it could not safely plan the request instead of falling through to an unbounded action route. Capability availability, environmental observations and verification quality depend on registered tools and the Windows runtime. Tests with fake tools establish orchestration behavior only; they are not live provider or desktop verification.
