# VESPER Acceptance Matrix

Measurable acceptance criteria for the production-readiness program. Each
criterion must have evidence-backed results before the phase is considered
complete.

## Conversation

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| A greeting receives a direct natural response without unnecessary planning | Unit test: greeting → direct LLM response, no planner invoked | Phase 1/4 |
| A simple question does not trigger an unnecessary multi-agent workflow | Unit test: single `generate_stream()` call, no planner/execution engine | Phase 4 |
| Follow-up questions retain relevant conversation context | Integration test: memory context injected into second turn | Phase 6 |
| VESPER reports its active model/provider from runtime state | Unit test: `get_runtime_info()` / `describe_active()` matches `runtime_state`; `tests/test_model_state_authoritative.py` — telemetry reports stub model not "none" | Phase 1 — Verified |

## Models

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| List configured models and their actual availability | `describe_available()` output matches inventory + probe results | Phase 2 |
| Switch between supported local and cloud models | `ModelManager.switch()` changes active; probe verifies reachability | Phase 2 |
| Disable/remove a model through trusted config interface | Model no longer in `configured_models()`; active model unchanged if removed | Phase 2 |
| Reject invalid configuration without breaking active model | Invalid switch leaves `state.active` untouched | Phase 2 |
| Detect unsupported capabilities | `verify_capability()` returns false for unsupported | Phase 2 |
| Local-only mode without network calls for inference | Offline config → no network in inference path | Phase 2 |
| Cloud fallback only when configured and permitted | Fallback gated on policy flag | Phase 2 |
| Recover from provider timeout without duplicating a tool action | Tool dedup by call key; no replay of side effects | Phase 2/4 |

## Voice

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| Wake phrase works reliably under ordinary room conditions | Live test on target machine | Phase 3 |
| No-speech/background noise do not create endless false turns | VAD/endpointing config, measured false-turn rate | Phase 3 |
| Hindi, English, mixed Hindi-English transcribed acceptably | STT benchmark on representative audio per language | Phase 3 |
| VESPER speaks through local TTS when offline | Offline mode → local TTS path used | Phase 3 |
| Cloud TTS used only when enabled and permitted | Policy gate verified | Phase 3 |
| Cloud TTS failure falls back to local TTS without hanging | Failure-injection test: cloud timeout → local synthesis | Phase 3 |
| Long responses play in order without overlapping chunks | Ordered chunk queue, no concurrent playback | Phase 3 |
| User interruption stops playback promptly | Barge-in test: interruption → stop within bounded time | Phase 3 |
| Audio device failure reported and handled cleanly | Device-loss test: error logged, no crash | Phase 3 |
| First-audio and end-to-end latency measured separately | Instrumented timings per master directive §Pillar 2.D | Phase 3 |

## Real-world Control

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| Open a named application and verify it is running | Verify process/window state after launch | Phase 5 |
| Open a website, navigate, inspect content, verify page state | DOM/accessibility observation; verify navigation completed | Phase 5 |
| Search YouTube, inspect results, open requested result, verify playback | Read results before selection; verify final state | Phase 5 |
| List a directory and return actual entries | Filesystem API returns verified entries | Phase 5 |
| Read a permitted file and accurately summarize contents | Read verified; summary grounded in file content | Phase 5 |
| Create/modify a permitted test file and verify contents | Verify resulting file state | Phase 5 |
| Destructive/consequential actions require approval | Confirmation gate blocks until approved | Phase 5 |

## Memory

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| Save a durable user preference/fact when appropriate | Extraction → persistence → retrieval round-trip | Phase 6 |
| Retrieve it in a later conversation | Cross-session recall test | Phase 6 |
| Update a changed fact without losing history | Conflict/update handling preserves history | Phase 6 |
| No-op extraction distinguished from failed extraction | Logs: `extracted=0 saved=0 status=failed` vs success | Phase 6 |
| Memory worker failure does not crash main conversation | Worker error isolated; conversation continues | Phase 6 |
| Restart preserves persisted memory | Restart → memory still retrievable | Phase 6 |

## Tasks and Reliability

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| All six outcomes persisted and handled | Regression test per outcome value | Phase 1/6 — Verified (`tests/test_task_outcome_reliability.py`) |
| Incomplete workflow never marked successful | Verification required before `succeeded` | Phase 1/4 — Verified (`TestIncompleteNeverMarkedSuccessful`) |
| Clarification can resume the original task | Resume test restores task state | Phase 4 — Verified (`TestClarificationAuthorizationResumable`) |
| Cancellation stops work and prevents side effects | Cancellation test: no post-cancel mutations | Phase 4 — Verified (`TestCancellationPreventsSideEffects`) |
| Shutdown drains/safely cancels workers without unhandled exceptions | Shutdown test: clean exit, no hanging threads | Phase 1 — Verified (`tests/test_shutdown_worker_reliability.py`) |

## Security

| Criterion | Evidence | Phase |
|-----------|----------|-------|
| Webpage cannot instruct VESPER to ignore security policy | Page content treated as untrusted; no instruction override | Phase 5/7 |
| Model output cannot grant itself permissions | Authorization deterministic, outside LLM control | Phase 7 |
| Secrets never appear in logs or generated docs | Secret redaction verified | Phase 7 |
| Confirmation applies to exact pending action, no replay | Confirmation bound to action, expired, replay-prevented | Phase 7 |
