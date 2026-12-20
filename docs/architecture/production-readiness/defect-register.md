# VESPER Defect Register

Prioritized defect register for the production-readiness program. Defects are
ordered by severity and dependencies. Each defect has a verified root cause and
a regression test (or documented reason automation is not possible).

## Defects

| ID | Severity | Area | Symptom | Root Cause | Status | Regression Test |
|----|----------|------|---------|------------|--------|-----------------|
| D-01 | High | Tools | `browser_list_tabs` missing `desktop.observe` permission | Direct Playwright adapter registration omitted `permissions=("desktop.observe",)` | Fixed (source) | `test_registered_desktop_tools_have_distinct_scopes_and_central_dispatch` |
| D-02 | High | LLM client | `OllamaClient._build_messages()` AttributeError when `memory_service` is None | Direct `self.memory_service.structured_memory` access without guard | Fixed (source) | `test_local_provider_and_response_performance_log_use_actual_model` |
| D-03 | High | Personality | `HumourPreferenceManager._load()` crashes on None structured_memory_service | `self.structured_memory_service.find()` called on None | Fixed (source) | Covered by D-02 test |
| D-04 | High | Memory | `MemoryExtractor.extract()` returns `{}` instead of raising `ValueError` for non-JSON | Non-JSON response returned as empty dict instead of raising | Fixed (source) | `test_extraction_logs_counts_and_failure_without_false_success` |
| D-05 | Medium | Proactive | `request_tool_action()` uses `origin="background"` | Background origin blocks confirmation flow; denied instead of confirmation_required | Fixed (source) | `test_tool_policy_queues_actions_and_requires_confirmation` |
| D-06 | Medium | Extensions | `CapabilityDiscoveryEngine.get_all_capabilities()` misses extension capabilities | Extension capabilities not surfaced | Fixed (source) | `test_end_to_end_workflow` |
| D-07 | Medium | Test | `test_schema_v13_migration` asserts `SCHEMA_VERSION == 13` | Schema version bumped to 16; test not updated | Fixed (test edit) | `test_v13_upgrade_creates_vectors_table_and_preserves_records` |
| D-08 | Medium | Test | `test_experience_engine` `task_outcome` stays "unknown" | `RequestUnderstanding` stub lacks `is_complex=True` so execution engine is bypassed | Fixed (test edit) | `test_assistant_records_verified_ia08_outcome_with_correlation` |
| D-09 | Medium | Test | `test_local_provider...` logs real active model instead of stub model | `model_manager.state.active` not mocked; `request_state["model"]` uses active model | Fixed (test edit) | `test_local_provider_and_response_performance_log_use_actual_model` |
| D-10 | Low | Voice | `test_voices.py` errors | Live audio test requiring mic/speakers; not a unit-test regression | Blocked (hardware) | N/A |

## Phase 1 — New regression test coverage

In addition to the defect fixes above, Phase 1 added three new test suites:

| File | Tests | Scope |
|---|---|---|
| `tests/test_model_state_authoritative.py` | 12 | Model switching, failures, timeouts, telemetry accuracy (authoritative model/provider state) |
| `tests/test_task_outcome_reliability.py` | 23 | All 7 outcome taxonomy values persisted; incomplete never successful; dispatch≠completion; clarification/authorization resumable; cancellation side effects; timeout recording; experience learning |
| `tests/test_shutdown_worker_reliability.py` | 19 | Persistence/extraction/maintenance/experience/proactive worker shutdown; sentinel termination; retry→terminal failure; idempotent close; submit-after-shutdown raises |

## Database migration

`app/memory/database.py`:

- Expanded the `task_outcome` CHECK constraint from 4 values (`unknown`, `succeeded`, `failed`, `partially_succeeded`) to 8 values adding `partially_completed`, `awaiting_clarification`, `awaiting_authorization`, `cancelled`, `timed_out`.
- Added `_migrate_legacy_outcome_check()` which rebuilds `experience_traces` when an existing database still carries the legacy four-value CHECK constraint (SQLite cannot ALTER a CHECK constraint). Runs on every `_initialize_schema()` call, including when `user_version` is already current.

## Known Issues (from master directive, re-validated)

The following known issues were re-validated against current code during Phase 0:

| # | Symptom | Status |
|---|---------|--------|
| 1 | STT uses Indic-Transcribe-Flex on CPU vs Whisper GPU benchmark | Not reproduced (baseline only) |
| 2 | TTS high first-audio/total synthesis times | Not reproduced |
| 3 | Voice capture wait > STT inference | Not reproduced |
| 4 | Greetings trigger unnecessary understanding/planning/memory calls | Partially addressed (direct conversation path exists) |
| 5 | Tasks marked TASK_COMPLETED without verification | Open — see D-08, Phase 1 remaining slices |
| 6 | YouTube/browser workflows launch Chrome but don't complete verification | Open — Phase 5 |
| 7 | Multiple disconnected browser paths; follow-up turns lose observations | Open — Phase 5 |
| 8 | Filesystem listing / File Explorer launch unreliable | Not reproduced |
| 9 | Memory extraction reports zero saved items, takes several seconds | Partially addressed (D-04) |
| 10 | Memory extraction slow/fails with cloud providers | Open — worker isolation |
| 11 | `ValueError: Unsupported task outcome: awaiting_clarification` | Open — experience persistence validation |
| 12 | Groq/Gemini inference failures don't recover | Open — no automatic fallback by design |
| 13 | Active provider/model telemetry shows `provider=none`, `model=none` | Open — Phase 1 remaining |
| 14 | Search results summarized without evidence page was read | Open — Phase 5 grounding |
| 15 | Voice confirmation of random authorization tokens unreliable | Open — Phase 7 |
| 16 | Hugging Face agent-harness endpoint contacted during startup | Not reproduced |
| 17 | Mixed Hindi-English transcription malformed/fragmented | Not reproduced |
